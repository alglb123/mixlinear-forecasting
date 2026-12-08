"""PSLoss (Patch-wise Structural Loss + GDW) ablation on MixLinear."""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))

from compact_gate import FusionGate, GatedPredictor
from dataset_registry import DATASET_SPECS, build_mixlinear, load_windows_ext, read_json, save_json, silence_mixlinear
from extra_baselines import evaluate_model
from run_attribution_ablation import fit_table_closed_form, train_equal_budget

silence_mixlinear()


def infer_patch_geometry(train_windows: torch.Tensor, lookback: int, horizon: int):
    y = train_windows[:, lookback:]
    centered = y - y.mean(dim=1, keepdim=True)
    mag = torch.fft.rfft(centered, dim=1).abs().mean(dim=(0, 2))
    if len(mag) <= 1:
        patch_len = max(8, horizon // 4)
    else:
        dom_freq = int(mag[1:].argmax().item()) + 1
        patch_len = max(8, min(horizon // 2, round(horizon / dom_freq)))
    stride = max(4, patch_len // 2)
    return int(patch_len), int(stride)


def patch_structural_terms(pred: torch.Tensor, target: torch.Tensor, patch_len: int, stride: int):
    p_hat = pred.unfold(1, patch_len, stride)    # [B, Np, C, P]
    p_true = target.unfold(1, patch_len, stride)  # [B, Np, C, P]

    # 1. Correlation loss: 1 - Pearson(p_hat, p_true)
    dh = p_hat - p_hat.mean(dim=-1, keepdim=True)
    dt = p_true - p_true.mean(dim=-1, keepdim=True)
    cov = (dh * dt).sum(dim=-1)
    denom = (dh.square().sum(dim=-1).clamp_min(1e-12) * dt.square().sum(dim=-1).clamp_min(1e-12)).sqrt() + 1e-6
    rho = (cov / denom).clamp(-1.0, 1.0)
    l_corr = (1.0 - rho).mean()

    # 2. Fluctuation KL divergence over patch steps
    q_true = torch.softmax(p_true, dim=-1)
    log_q_hat = torch.log_softmax(p_hat, dim=-1)
    l_fluct = (q_true * (q_true.clamp_min(1e-8).log() - log_q_hat)).sum(dim=-1).mean()

    # 3. Mean absolute patch discrepancy
    l_mean = (p_hat.mean(dim=-1) - p_true.mean(dim=-1)).abs().mean()
    return l_corr, l_fluct, l_mean


def flatten_grads(grads):
    vecs = []
    for g in grads:
        if g is None:
            continue
        if g.is_complex():
            vecs.append(torch.view_as_real(g).reshape(-1))
        else:
            vecs.append(g.reshape(-1))
    if not vecs:
        return torch.zeros(1)
    return torch.cat(vecs)


@torch.no_grad()
def eval_patch_corr(model, windows, lookback, batch_size, patch_len, stride):
    model.eval()
    corrs = []
    eff_bs = max(batch_size, 1024)
    for xy in windows.split(eff_bs):
        pred = model(xy[:, :lookback].contiguous())
        target = xy[:, lookback:]
        l_corr, _, _ = patch_structural_terms(pred, target, patch_len, stride)
        corrs.append(1.0 - float(l_corr.item()))
    return float(np.mean(corrs))


def train_psloss_variant(dataset: str, horizon: int, seed: int, variant: str, lam: float,
                         train, val, test, patch_len: int, stride: int, lookback: int = 336):
    sp = DATASET_SPECS[dataset]
    C = train.shape[-1]
    if dataset == 'Weather':
        train_fit = train[::5]
        B = 256
        max_epochs = 10
        patience = 4
    elif dataset in ('ETTh1', 'ETTh2'):
        train_fit = train
        B = 512
        max_epochs = 12
        patience = 4
    else:
        train_fit = train
        B = sp['batch']
        max_epochs = 30
        patience = sp['patience']
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_mixlinear(lookback, horizon, C, sp['period'], sp['alpha'], sp['lpf'])
    opt = torch.optim.Adam(model.parameters(), lr=sp['lr'])
    torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=sp['lr'], epochs=max_epochs, steps_per_epoch=max(1, len(train_fit) // B), pct_start=0.3)

    ref_params = [model.TLinear2.weight, model.FLinear2.weight]
    ntrain = (len(train_fit) // B) * B
    best_val = float('inf')
    best_epoch = 0
    best_state = None
    t0 = time.perf_counter()

    active_flags = {
        'mse_only': (False, False, False, False),
        'fixed_psloss': (True, True, True, False),
        'gdw_psloss': (True, True, True, True),
        'no_corr': (False, True, True, True),
        'no_fluct': (True, False, True, True),
        'no_mean': (True, True, False, True),
    }
    use_corr, use_fluct, use_mean, use_gdw = active_flags[variant]

    epoch = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        rng = torch.Generator().manual_seed(seed + 100003 * epoch)
        for ids in torch.randperm(len(train_fit), generator=rng)[:ntrain].split(B):
            xy = train_fit[ids]
            pred = model(xy[:, :lookback].contiguous())
            target = xy[:, lookback:]
            l_mse = (pred - target).square().mean()

            if variant == 'mse_only':
                loss = l_mse
            else:
                l_corr, l_fluct, l_mean = patch_structural_terms(pred, target, patch_len, stride)
                terms = []
                if use_corr:
                    terms.append(l_corr)
                if use_fluct:
                    terms.append(l_fluct)
                if use_mean:
                    terms.append(l_mean)
                if use_gdw and len(terms) >= 2:
                    g_vecs = [
                        flatten_grads(torch.autograd.grad(t, ref_params, retain_graph=True, allow_unused=True))
                        for t in terms
                    ]
                    g_avg = torch.stack(g_vecs, dim=0).mean(dim=0)
                    avg_norm = g_avg.norm()
                    weights = [
                        (avg_norm / gv.norm().clamp_min(1e-8)).clamp(0.0, 10.0).detach()
                        for gv in g_vecs
                    ]
                    l_ps = sum(w * t for w, t in zip(weights, terms)) / len(terms)
                else:
                    l_ps = sum(terms) / len(terms)
                loss = l_mse + lam * l_ps

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        val_m = evaluate_model(model, val, lookback, B, collect_channel=False)
        if val_m['mse'] <= best_val:
            best_val = val_m['mse']
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= patience:
            break
        opt.param_groups[0]['lr'] = sp['lr'] * (0.8 ** max(0, epoch - 3))

    elapsed = round(time.perf_counter() - t0, 2)
    model.load_state_dict(best_state)
    test_m = evaluate_model(model, test, lookback, B, collect_channel=True)
    pcorr = eval_patch_corr(model, test, lookback, B, patch_len, stride)
    return model, {
        'variant': variant,
        'lambda': lam,
        'epochs_run': epoch,
        'best_epoch': best_epoch,
        'sec_per_epoch': round(elapsed / max(1, epoch), 3),
        'elapsed_seconds': elapsed,
        'val_mse': float(best_val),
        'test': test_m,
        'test_patch_corr': pcorr,
    }


def run_cell(dataset: str, horizon: int, seed: int, out_dir: Path, lam_grid=(0.05, 0.2),
             locked_fixed_lam=None, locked_gdw_lam=None):
    cell_dir = out_dir / f'{dataset}_H{horizon}_s{seed}'
    if (cell_dir / 'summary.json').is_file():
        print(f'[SKIP] {cell_dir.name}', flush=True)
        return read_json(cell_dir / 'summary.json')

    lookback = 336
    sp = DATASET_SPECS[dataset]
    train_stride = 5 if dataset == 'Weather' else 1
    B = 256 if dataset == 'Weather' else (512 if dataset in ('ETTh1', 'ETTh2') else sp['batch'])
    (train, val, test), borders, cols, digest = load_windows_ext(dataset, lookback, horizon, 'comparison')
    train_fit = train[::train_stride]
    C = len(cols)
    patch_len, stride = infer_patch_geometry(train, lookback, horizon)

    cell_dir.mkdir(parents=True, exist_ok=True)
    partial_path = cell_dir / 'partial.json'
    results = read_json(partial_path) if partial_path.is_file() else {}

    if 'mse_only' not in results:
        _, res_mse = train_psloss_variant(dataset, horizon, seed, 'mse_only', 0.0, train, val, test, patch_len, stride, lookback)
        results['mse_only'] = res_mse
        save_json(partial_path, results)

    if 'fixed_psloss' not in results:
        f_grid = [locked_fixed_lam] if locked_fixed_lam is not None else lam_grid
        fixed_cands = [train_psloss_variant(dataset, horizon, seed, 'fixed_psloss', lam, train, val, test, patch_len, stride, lookback)[1] for lam in f_grid]
        best_fixed = min(fixed_cands, key=lambda x: x['val_mse'])
        results['fixed_psloss'] = {**best_fixed, 'val_grid': {str(r['lambda']): r['val_mse'] for r in fixed_cands}}
        save_json(partial_path, results)

    gdw_pt = cell_dir / 'best_gdw.pt'
    if 'gdw_psloss' not in results or not gdw_pt.is_file():
        g_grid = [locked_gdw_lam] if locked_gdw_lam is not None else lam_grid
        gdw_cands = [train_psloss_variant(dataset, horizon, seed, 'gdw_psloss', lam, train, val, test, patch_len, stride, lookback) for lam in g_grid]
        best_gdw_model, best_gdw = min(gdw_cands, key=lambda x: x[1]['val_mse'])
        torch.save(best_gdw_model.state_dict(), gdw_pt)
        results['gdw_psloss'] = {**best_gdw, 'val_grid': {str(r['lambda']): r['val_mse'] for _, r in gdw_cands}}
        save_json(partial_path, results)
    else:
        best_gdw = results['gdw_psloss']
        best_gdw_model = build_mixlinear(lookback, horizon, C, sp['period'], sp['alpha'], sp['lpf'])
        best_gdw_model.load_state_dict(torch.load(gdw_pt, map_location='cpu', weights_only=True))

    if 'gdw_psloss_joint_gate' not in results:
        tbl = fit_table_closed_form(best_gdw_model, train_fit, lookback, horizon, C, sp['alpha'], B)
        gate = FusionGate('table', C, sp['alpha'])
        with torch.no_grad():
            gate.logits.copy_(torch.logit(tbl, eps=0.005))
        jm = GatedPredictor(best_gdw_model, gate, freeze_backbone=False)
        ti = train_equal_budget(
            jm, train_fit, val, lookback, B, seed,
            [{'params': jm.backbone.parameters(), 'lr': 0.001}, {'params': jm.gate.parameters(), 'lr': 0.01}],
        )
        results['gdw_psloss_joint_gate'] = {
            'variant': 'gdw_psloss_joint_gate',
            'lambda': best_gdw['lambda'],
            'val_mse': ti['best_val_mse'],
            'best_epoch': ti['best_epoch'],
            'test': evaluate_model(jm, test, lookback, B, collect_channel=True),
            'test_patch_corr': eval_patch_corr(jm, test, lookback, B, patch_len, stride),
        }
        save_json(partial_path, results)

    if seed == 2023:
        sel_lam = best_gdw['lambda']
        for ab_name in ('no_corr', 'no_fluct', 'no_mean'):
            if ab_name not in results:
                _, r_ab = train_psloss_variant(dataset, horizon, seed, ab_name, sel_lam, train, val, test, patch_len, stride, lookback)
                results[ab_name] = r_ab
                save_json(partial_path, results)

    summary = {
        'dataset': dataset, 'lookback': lookback, 'horizon': horizon, 'seed': seed,
        'train_stride': train_stride,
        'patch_len': patch_len, 'stride': stride, 'borders': borders, 'columns': cols,
        'data_sha256': digest, 'results': results,
    }
    save_json(cell_dir / 'summary.json', summary)
    for tmpf in (partial_path, gdw_pt):
        if tmpf.is_file():
            tmpf.unlink()
    print(
        f'[PSLoss DONE] {dataset} H={horizon} s={seed} P_len={patch_len} '
        f'MSE={results["mse_only"]["test"]["mse"]:.5f} '
        f'GDW={results["gdw_psloss"]["test"]["mse"]:.5f} '
        f'GDW+Gate={results["gdw_psloss_joint_gate"]["test"]["mse"]:.5f} '
        f'corr={results["mse_only"]["test_patch_corr"]:.4f}->{results["gdw_psloss"]["test_patch_corr"]:.4f}',
        flush=True,
    )
    return summary


def run_dataset_horizon(task):
    import os
    ds, h, seeds, out_dir, threads = task
    os.environ['OMP_NUM_THREADS'] = str(threads)
    os.environ['MKL_NUM_THREADS'] = str(threads)
    torch.set_num_threads(threads)
    warnings.filterwarnings('ignore', message='Complex modules are a new feature')
    s0 = run_cell(ds, h, seeds[0], out_dir)
    lf = s0['results']['fixed_psloss']['lambda']
    lg = s0['results']['gdw_psloss']['lambda']
    for s in seeds[1:]:
        run_cell(ds, h, s, out_dir, locked_fixed_lam=lf, locked_gdw_lam=lg)


def aggregate_psloss(out_dir: Path):
    agg = {}
    for p in sorted(out_dir.glob('*_H*_s*/summary.json')):
        sm = read_json(p)
        key = f"{sm['dataset']}_H{sm['horizon']}"
        agg.setdefault(key, []).append(sm)
    summary_out = {}
    for key, sms in agg.items():
        variants = ['mse_only', 'fixed_psloss', 'gdw_psloss', 'gdw_psloss_joint_gate', 'no_corr', 'no_fluct', 'no_mean']
        summary_out[key] = {}
        for v in variants:
            sub = [sm['results'][v] for sm in sms if v in sm['results']]
            if not sub:
                continue
            summary_out[key][v] = {
                'n_seeds': len(sub),
                'test_mse_mean': float(np.mean([r['test']['mse'] for r in sub])),
                'test_mae_mean': float(np.mean([r['test']['mae'] for r in sub])),
                'patch_corr_mean': float(np.mean([r['test_patch_corr'] for r in sub])),
                'sec_per_epoch_mean': float(np.mean([r.get('sec_per_epoch', 0.0) for r in sub])),
            }
    save_json(out_dir / 'aggregate.json', summary_out)
    print('[Saved]', out_dir / 'aggregate.json', flush=True)


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor, as_completed
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', nargs='+', default=['ETTh1', 'ETTh2', 'Weather'])
    p.add_argument('--horizons', nargs='+', type=int, default=[96, 192, 336])
    p.add_argument('--seeds', nargs='+', type=int, default=[2023, 2024, 2025])
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--out', type=Path, default=ROOT / 'results' / 'psloss_ablation')
    args = p.parse_args()
    n_threads = 2 if args.workers <= 1 else 1
    tasks = []
    for ds in args.datasets:
        ds_seeds = [2023] if ds == 'Weather' else args.seeds
        for h in args.horizons:
            tasks.append((ds, h, ds_seeds, args.out, n_threads))
    if args.workers <= 1:
        for t in tasks:
            run_dataset_horizon(t)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_dataset_horizon, t) for t in tasks]
            for f in as_completed(futs):
                f.result()
    aggregate_psloss(args.out)
