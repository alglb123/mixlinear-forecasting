"""TimeAlign (future reconstruction + local/global segment alignment) ablation on MixLinear."""
import argparse
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))

from compact_gate import FusionGate, GatedPredictor
from dataset_registry import DATASET_SPECS, build_mixlinear, load_windows_ext, read_json, save_json, silence_mixlinear
from extra_baselines import evaluate_model
from run_attribution_ablation import fit_table_closed_form, train_equal_budget

silence_mixlinear()


def extract_history_segments(backbone, x: torch.Tensor) -> torch.Tensor:
    """Extract conv-smoothed historical segment tensor [B, C, P, N_x] without future info."""
    b, l, c = x.shape
    xc = x - x.mean(dim=1, keepdim=True)
    sig = xc.transpose(1, 2)
    smooth = backbone.conv1d(sig.reshape(-1, 1, l)).reshape_as(sig)
    return (sig + smooth).reshape(b, c, -1, backbone.period_len).transpose(2, 3)


class TimeAlignAux(nn.Module):
    """Training-only auxiliary branch; completely discarded at deployment."""
    def __init__(self, n_x: int, n_y: int, period: int, horizon: int):
        super().__init__()
        self.period = period
        self.horizon = horizon
        self.n_y = n_y
        hid = max(4, n_y)
        self.proj_x = nn.Linear(n_x, n_y)
        self.enc_y = nn.Sequential(nn.Linear(n_y, hid), nn.GELU(), nn.Linear(hid, n_y))
        self.dec_y = nn.Linear(n_y, n_y)

    def forward(self, hist_seg: torch.Tensor, y: torch.Tensor):
        b, h, c = y.shape
        mu_y = y.mean(dim=1, keepdim=True)
        yc = (y - mu_y).transpose(1, 2)  # [B, C, H]
        pad = self.n_y * self.period - h
        if pad > 0:
            yc = F.pad(yc, (0, pad))
        seg_y = yc.reshape(b, c, self.n_y, self.period).transpose(2, 3)  # [B, C, P, N_y]
        z_y = self.enc_y(seg_y)  # [B, C, P, N_y]
        seg_rec = self.dec_y(z_y).transpose(2, 3).reshape(b, c, -1)[:, :, :h].transpose(1, 2)
        y_rec = seg_rec + mu_y

        z_hat = self.proj_x(hist_seg)  # [B, C, P, N_y]
        # Tokens: [B*C, N_y, P]
        zh_tok = F.normalize(z_hat.permute(0, 1, 3, 2).reshape(b * c, self.n_y, self.period), dim=-1)
        zy_tok = F.normalize(z_y.detach().permute(0, 1, 3, 2).reshape(b * c, self.n_y, self.period), dim=-1)
        l_local = F.mse_loss(zh_tok, zy_tok)
        g_h = torch.bmm(zh_tok, zh_tok.transpose(1, 2))
        g_y = torch.bmm(zy_tok, zy_tok.transpose(1, 2))
        l_global = F.mse_loss(g_h, g_y)
        l_rec = F.mse_loss(y_rec, y)
        return l_rec, l_local, l_global


def deploy_predict(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Strictly history-only deployment interface."""
    return model(x)


def train_timealign_variant(dataset: str, horizon: int, seed: int, variant: str, beta: float,
                            train, val, test, lookback: int = 336):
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
    n_x = lookback // sp['period']
    n_y = math.ceil(horizon / sp['period'])
    aux = TimeAlignAux(n_x, n_y, sp['period'], horizon) if variant != 'base_mse' else None

    params = list(model.parameters()) + (list(aux.parameters()) if aux is not None else [])
    opt = torch.optim.Adam(params, lr=sp['lr'])
    torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=sp['lr'], epochs=max_epochs, steps_per_epoch=max(1, len(train_fit) // B), pct_start=0.3)

    ntrain = (len(train_fit) // B) * B
    best_val = float('inf')
    best_epoch = 0
    best_state = None
    t0 = time.perf_counter()

    epoch = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        if aux is not None:
            aux.train()
        rng = torch.Generator().manual_seed(seed + 100003 * epoch)
        for ids in torch.randperm(len(train_fit), generator=rng)[:ntrain].split(B):
            xy = train_fit[ids]
            x = xy[:, :lookback].contiguous()
            y = xy[:, lookback:]
            pred = model(x)
            l_pred = (pred - y).square().mean()
            if variant == 'base_mse':
                loss = l_pred
            else:
                hist_seg = extract_history_segments(model, x)
                l_rec, l_local, l_global = aux(hist_seg, y)
                if variant == 'rec_local':
                    loss = l_pred + l_rec + beta * l_local
                elif variant == 'timealign_full':
                    loss = l_pred + l_rec + beta * (l_local + l_global)
                else:
                    raise ValueError(variant)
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
    model.eval()

    with torch.no_grad():
        probe_x = test[:8, :lookback].contiguous()
        out_a = deploy_predict(model, probe_x)
        out_b = deploy_predict(model, probe_x.clone())
        leak_diff = float((out_a - out_b).abs().max().item())

    test_m = evaluate_model(model, test, lookback, B, collect_channel=True)
    return model, {
        'variant': variant,
        'beta': beta,
        'epochs_run': epoch,
        'best_epoch': best_epoch,
        'sec_per_epoch': round(elapsed / max(1, epoch), 3),
        'elapsed_seconds': elapsed,
        'val_mse': float(best_val),
        'test': test_m,
        'deploy_determinism_diff': leak_diff,
    }


def run_cell(dataset: str, horizon: int, seed: int, out_dir: Path, beta_grid=(0.05, 0.2),
             locked_loc_beta=None, locked_full_beta=None):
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

    cell_dir.mkdir(parents=True, exist_ok=True)
    partial_path = cell_dir / 'partial.json'
    results = read_json(partial_path) if partial_path.is_file() else {}

    if 'base_mse' not in results:
        _, res_base = train_timealign_variant(dataset, horizon, seed, 'base_mse', 0.0, train, val, test, lookback)
        results['base_mse'] = res_base
        save_json(partial_path, results)

    if 'rec_local' not in results:
        loc_grid = [locked_loc_beta] if locked_loc_beta is not None else beta_grid
        loc_cache = results.setdefault('_rec_local_betas', {})
        for b in loc_grid:
            bk = str(b)
            if bk not in loc_cache:
                _, r_b = train_timealign_variant(dataset, horizon, seed, 'rec_local', b, train, val, test, lookback)
                loc_cache[bk] = r_b
                save_json(partial_path, results)
        cands_loc = [loc_cache[str(b)] for b in loc_grid]
        best_loc = min(cands_loc, key=lambda r: r['val_mse'])
        results['rec_local'] = {**best_loc, 'val_grid': {str(r['beta']): r['val_mse'] for r in cands_loc}}
        results.pop('_rec_local_betas', None)
        save_json(partial_path, results)

    full_pt = cell_dir / 'best_full.pt'
    if 'timealign_full' not in results or not full_pt.is_file():
        full_grid = [locked_full_beta] if locked_full_beta is not None else beta_grid
        full_cache = results.setdefault('_timealign_full_betas', {})
        for b in full_grid:
            bk = str(b)
            b_pt = cell_dir / f'full_b{bk}.pt'
            if bk not in full_cache or not b_pt.is_file():
                m_b, r_b = train_timealign_variant(dataset, horizon, seed, 'timealign_full', b, train, val, test, lookback)
                torch.save(m_b.state_dict(), b_pt)
                full_cache[bk] = r_b
                save_json(partial_path, results)
        cands_full = [full_cache[str(b)] for b in full_grid]
        best_full = min(cands_full, key=lambda r: r['val_mse'])
        best_b_pt = cell_dir / f'full_b{best_full["beta"]}.pt'
        best_full_model = build_mixlinear(lookback, horizon, C, sp['period'], sp['alpha'], sp['lpf'])
        best_full_model.load_state_dict(torch.load(best_b_pt, map_location='cpu', weights_only=True))
        torch.save(best_full_model.state_dict(), full_pt)
        results['timealign_full'] = {**best_full, 'val_grid': {str(r['beta']): r['val_mse'] for r in cands_full}}
        results.pop('_timealign_full_betas', None)
        save_json(partial_path, results)
        for b in full_grid:
            b_pt = cell_dir / f'full_b{b}.pt'
            if b_pt.is_file():
                b_pt.unlink()
    else:
        best_full = results['timealign_full']
        best_full_model = build_mixlinear(lookback, horizon, C, sp['period'], sp['alpha'], sp['lpf'])
        best_full_model.load_state_dict(torch.load(full_pt, map_location='cpu', weights_only=True))

    if 'timealign_full_joint_gate' not in results:
        tbl = fit_table_closed_form(best_full_model, train_fit, lookback, horizon, C, sp['alpha'], B)
        gate = FusionGate('table', C, sp['alpha'])
        with torch.no_grad():
            gate.logits.copy_(torch.logit(tbl, eps=0.005))
        jm = GatedPredictor(best_full_model, gate, freeze_backbone=False)
        ti = train_equal_budget(
            jm, train_fit, val, lookback, B, seed,
            [{'params': jm.backbone.parameters(), 'lr': 0.001}, {'params': jm.gate.parameters(), 'lr': 0.01}],
        )
        results['timealign_full_joint_gate'] = {
            'variant': 'timealign_full_joint_gate',
            'beta': best_full['beta'],
            'val_mse': ti['best_val_mse'],
            'best_epoch': ti['best_epoch'],
            'test': evaluate_model(jm, test, lookback, B, collect_channel=True),
        }
        save_json(partial_path, results)

    summary = {
        'dataset': dataset, 'lookback': lookback, 'horizon': horizon, 'seed': seed,
        'train_stride': train_stride,
        'borders': borders, 'columns': cols, 'data_sha256': digest, 'results': results,
    }
    save_json(cell_dir / 'summary.json', summary)
    for tmpf in (partial_path, full_pt):
        if tmpf.is_file():
            tmpf.unlink()
    print(
        f'[TimeAlign DONE] {dataset} H={horizon} s={seed} '
        f'Base={results["base_mse"]["test"]["mse"]:.5f} '
        f'Full={results["timealign_full"]["test"]["mse"]:.5f} '
        f'Full+Gate={results["timealign_full_joint_gate"]["test"]["mse"]:.5f}',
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
    bl = s0['results']['rec_local']['beta']
    bf = s0['results']['timealign_full']['beta']
    for s in seeds[1:]:
        run_cell(ds, h, s, out_dir, locked_loc_beta=bl, locked_full_beta=bf)


def aggregate_timealign(out_dir: Path):
    agg = {}
    for p in sorted(out_dir.glob('*_H*_s*/summary.json')):
        sm = read_json(p)
        key = f"{sm['dataset']}_H{sm['horizon']}"
        agg.setdefault(key, []).append(sm)
    summary_out = {}
    for key, sms in agg.items():
        summary_out[key] = {}
        for v in ('base_mse', 'rec_local', 'timealign_full', 'timealign_full_joint_gate'):
            sub = [sm['results'][v] for sm in sms if v in sm['results']]
            summary_out[key][v] = {
                'n_seeds': len(sub),
                'test_mse_mean': float(np.mean([r['test']['mse'] for r in sub])),
                'test_mae_mean': float(np.mean([r['test']['mae'] for r in sub])),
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
    p.add_argument('--out', type=Path, default=ROOT / 'results' / 'timealign_ablation')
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
    aggregate_timealign(args.out)
