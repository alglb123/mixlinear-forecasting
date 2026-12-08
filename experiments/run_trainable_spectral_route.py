"""Trainable & soft-residual spectral routing (RouteTS-inspired) on MixLinear."""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))

from compact_gate import QUARTERS, FusionGate, branch_core, branch_outputs
from dataset_registry import DATASET_SPECS, build_mixlinear, load_windows_ext, read_json, save_json, silence_mixlinear
from extra_baselines import evaluate_model
from run_attribution_ablation import fit_table_closed_form, locate_backbone, train_equal_budget

silence_mixlinear()


def spectral_split(x: torch.Tensor, mode: str, k: int):
    """Split centered history x into periodic top-k/low-pass component p and residual (x-mu-p)."""
    mu = x.mean(dim=1, keepdim=True)
    centered = x - mu
    spec = torch.fft.rfft(centered, dim=1)
    band = torch.zeros_like(spec)
    max_f = spec.shape[1] - 1
    k_eff = min(k, max_f)
    if mode == 'low':
        band[:, 1:k_eff + 1] = spec[:, 1:k_eff + 1]
    elif mode == 'peak':
        ids = spec[:, 1:].abs().topk(k_eff, dim=1).indices + 1
        band.scatter_(1, ids, spec.gather(1, ids))
    else:
        raise ValueError(mode)
    p = torch.fft.irfft(band, n=x.shape[1], dim=1)
    return mu, centered - p, p


class SoftRoutedMixLinear(nn.Module):
    """Combines full-history branches and spectral-routed branches with per-channel strength gamma."""
    def __init__(self, backbone, gate: FusionGate, mode: str, k: int, *,
                 freeze_backbone: bool, hard_routing: bool = False, init_gamma: float = 0.0):
        super().__init__()
        self.backbone = backbone.requires_grad_(not freeze_backbone)
        self.gate = gate
        self.mode = mode
        self.k = k
        self.hard_routing = hard_routing
        if hard_routing:
            self.register_buffer('gamma', torch.ones(1, 1, backbone.enc_in))
        else:
            self.gamma = nn.Parameter(torch.full((1, 1, backbone.enc_in), float(init_gamma)))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        mu, res, p = spectral_split(history, self.mode, self.k)
        h = self.backbone.pred_len
        alpha = self.gate().repeat_interleave(h // QUARTERS, dim=1)
        t_route, _ = branch_core(self.backbone, res)
        _, f_route = branch_core(self.backbone, p)
        pred_route = mu + f_route + (t_route - f_route) * alpha
        if self.hard_routing:
            return pred_route
        t_full, f_full = branch_core(self.backbone, res + p)
        pred_full = mu + f_full + (t_full - f_full) * alpha
        g = self.gamma.clamp(0.0, 1.0)
        return (1.0 - g) * pred_full + g * pred_route


def train_e2e_routed(dataset: str, horizon: int, seed: int, mode: str, k: int, hard_routing: bool,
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
    backbone = build_mixlinear(lookback, horizon, C, sp['period'], sp['alpha'], sp['lpf'])
    gate = FusionGate('table', C, sp['alpha'])
    model = SoftRoutedMixLinear(
        backbone, gate, mode, k, freeze_backbone=False,
        hard_routing=hard_routing, init_gamma=1.0 if hard_routing else 0.5,
    )
    opt = torch.optim.Adam(model.parameters(), lr=sp['lr'])
    torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=sp['lr'], epochs=max_epochs, steps_per_epoch=max(1, len(train_fit) // B), pct_start=0.3)
    ntrain = (len(train_fit) // B) * B
    best_val = float('inf')
    best_epoch = 0
    best_state = None
    t0 = time.perf_counter()

    epoch = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        rng = torch.Generator().manual_seed(seed + 100003 * epoch)
        for ids in torch.randperm(len(train_fit), generator=rng)[:ntrain].split(B):
            xy = train_fit[ids]
            loss = (model(xy[:, :lookback].contiguous()) - xy[:, lookback:]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        val_m = evaluate_model(model, val, lookback, B, collect_channel=False)
        if val_m['mse'] <= best_val:
            best_val = val_m['mse']
            best_epoch = epoch
            best_state = {kk: vv.detach().clone() for kk, vv in model.state_dict().items()}
        if epoch - best_epoch >= patience:
            break
        opt.param_groups[0]['lr'] = sp['lr'] * (0.8 ** max(0, epoch - 3))

    model.load_state_dict(best_state)
    test_m = evaluate_model(model, test, lookback, B, collect_channel=True)
    gamma_vals = model.gamma.detach().clamp(0.0, 1.0).squeeze().tolist()
    return {
        'mode': mode, 'k': k, 'hard_routing': hard_routing,
        'best_epoch': best_epoch, 'epochs_run': epoch,
        'val_mse': float(best_val), 'test': test_m,
        'mean_gamma': float(np.mean(gamma_vals)),
        'elapsed_seconds': round(time.perf_counter() - t0, 2),
    }


def get_backbone_path(dataset: str, horizon: int, seed: int):
    if horizon == 96:
        try:
            return locate_backbone(dataset, seed)
        except FileNotFoundError:
            pass
    cand = ROOT / 'results' / 'multi_horizon_benchmark' / 'backbones' / f'{dataset}_MixLinear_L336_H{horizon}_s{seed}'
    if (cand / 'best.pt').is_file():
        return cand
    raise FileNotFoundError(f'Missing backbone for {dataset} H={horizon} s={seed}')


def run_cell(dataset: str, horizon: int, seed: int, out_dir: Path, k_grid=(1, 2, 4)):
    cell_dir = out_dir / f'{dataset}_H{horizon}_s{seed}'
    if (cell_dir / 'summary.json').is_file():
        print(f'[SKIP] {cell_dir.name}', flush=True)
        return read_json(cell_dir / 'summary.json')

    lookback = 336
    sp = DATASET_SPECS[dataset]
    train_stride = 5 if dataset == 'Weather' else 1
    B = 256 if dataset == 'Weather' else (512 if dataset in ('ETTh1', 'ETTh2') else sp['batch'])
    bb_dir = get_backbone_path(dataset, horizon, seed)
    cfg = read_json(bb_dir / 'summary.json')['config']
    (train, val, test), borders, cols, digest = load_windows_ext(dataset, lookback, horizon, 'comparison')
    train_fit = train[::train_stride]
    C = len(cols)
    weights = torch.load(bb_dir / 'best.pt', map_location='cpu', weights_only=True)

    def make_bb(requires_grad):
        m = build_mixlinear(lookback, horizon, C, cfg['period'], cfg['alpha'], cfg['lpf'])
        m.load_state_dict(weights)
        m.requires_grad_(requires_grad)
        return m

    bb0 = make_bb(False).eval()
    tbl = fit_table_closed_form(bb0, train_fit, lookback, horizon, C, cfg['alpha'], B)

    cell_dir.mkdir(parents=True, exist_ok=True)
    partial_path = cell_dir / 'partial.json'
    results = read_json(partial_path) if partial_path.is_file() else {}

    from compact_gate import GatedPredictor
    if 'unrouted_frozen' not in results:
        g_ref = FusionGate('table', C, cfg['alpha'])
        with torch.no_grad():
            g_ref.logits.copy_(torch.logit(tbl, eps=0.005))
        m_unrouted_frz = GatedPredictor(make_bb(False), g_ref, freeze_backbone=True)
        results['unrouted_frozen'] = {
            'val_mse': evaluate_model(m_unrouted_frz, val, lookback, B, collect_channel=False)['mse'],
            'test': evaluate_model(m_unrouted_frz, test, lookback, B, collect_channel=True),
        }
        save_json(partial_path, results)

    if 'unrouted_joint' not in results:
        g_jt = FusionGate('table', C, cfg['alpha'])
        with torch.no_grad():
            g_jt.logits.copy_(torch.logit(tbl, eps=0.005))
        m_unrouted_jnt = GatedPredictor(make_bb(True), g_jt, freeze_backbone=False)
        ti_j = train_equal_budget(
            m_unrouted_jnt, train_fit, val, lookback, B, seed,
            [{'params': m_unrouted_jnt.backbone.parameters(), 'lr': 0.001}, {'params': m_unrouted_jnt.gate.parameters(), 'lr': 0.01}],
        )
        results['unrouted_joint'] = {
            'val_mse': ti_j['best_val_mse'],
            'test': evaluate_model(m_unrouted_jnt, test, lookback, B, collect_channel=True),
        }
        save_json(partial_path, results)

    for mode in ('low', 'peak'):
        if f'frozen_hard_{mode}' in results and f'frozen_soft_{mode}' in results:
            continue
        hard_cands = []
        soft_cands = []
        for k in k_grid:
            g_h = FusionGate('table', C, cfg['alpha'])
            with torch.no_grad():
                g_h.logits.copy_(torch.logit(tbl, eps=0.005))
            m_h = SoftRoutedMixLinear(make_bb(False), g_h, mode, k, freeze_backbone=True, hard_routing=True)
            hard_cands.append({
                'k': k,
                'val_mse': evaluate_model(m_h, val, lookback, B, collect_channel=False)['mse'],
                'test': evaluate_model(m_h, test, lookback, B, collect_channel=True),
            })

            g_s = FusionGate('table', C, cfg['alpha'])
            with torch.no_grad():
                g_s.logits.copy_(torch.logit(tbl, eps=0.005))
            m_s = SoftRoutedMixLinear(make_bb(False), g_s, mode, k, freeze_backbone=True, hard_routing=False, init_gamma=0.0)
            ti_s = train_equal_budget(
                m_s, train_fit, val, lookback, B, seed,
                [{'params': [m_s.gamma], 'lr': 0.02}, {'params': m_s.gate.parameters(), 'lr': 0.01}],
            )
            soft_cands.append({
                'k': k,
                'val_mse': ti_s['best_val_mse'],
                'best_epoch': ti_s['best_epoch'],
                'mean_gamma': float(m_s.gamma.detach().clamp(0.0, 1.0).mean().item()),
                'test': evaluate_model(m_s, test, lookback, B, collect_channel=True),
            })
        best_h = min(hard_cands, key=lambda r: r['val_mse'])
        best_s = min(soft_cands, key=lambda r: r['val_mse'])
        results[f'frozen_hard_{mode}'] = {**best_h, 'k_grid': {str(r['k']): r['val_mse'] for r in hard_cands}}
        results[f'frozen_soft_{mode}'] = {**best_s, 'k_grid': {str(r['k']): r['val_mse'] for r in soft_cands}}
        save_json(partial_path, results)

    k_low = results['frozen_hard_low']['k']
    k_peak = results['frozen_hard_peak']['k']
    for key_name, mode, hard, k_sel in [
        ('e2e_hard_low', 'low', True, k_low),
        ('e2e_hard_peak', 'peak', True, k_peak),
        ('e2e_soft_peak', 'peak', False, k_peak),
    ]:
        if key_name not in results:
            results[key_name] = train_e2e_routed(dataset, horizon, seed, mode, k_sel, hard, train, val, test, lookback)
            save_json(partial_path, results)

    summary = {
        'dataset': dataset, 'lookback': lookback, 'horizon': horizon, 'seed': seed,
        'train_stride': train_stride,
        'borders': borders, 'columns': cols, 'data_sha256': digest, 'results': results,
    }
    save_json(cell_dir / 'summary.json', summary)
    if partial_path.is_file():
        partial_path.unlink()
    print(
        f'[SpecRoute DONE] {dataset} H={horizon} s={seed} '
        f'UnrJnt={results["unrouted_joint"]["test"]["mse"]:.5f} '
        f'FrzHardPk={results["frozen_hard_peak"]["test"]["mse"]:.5f} '
        f'FrzSoftPk={results["frozen_soft_peak"]["test"]["mse"]:.5f} '
        f'E2EHardPk={results["e2e_hard_peak"]["test"]["mse"]:.5f} '
        f'E2ESoftPk={results["e2e_soft_peak"]["test"]["mse"]:.5f}',
        flush=True,
    )
    return summary


def worker_run(task):
    import os
    ds, h, s, out_dir, threads = task
    os.environ['OMP_NUM_THREADS'] = str(threads)
    os.environ['MKL_NUM_THREADS'] = str(threads)
    torch.set_num_threads(threads)
    warnings.filterwarnings('ignore', message='Complex modules are a new feature')
    run_cell(ds, h, s, out_dir)


def aggregate_routing(out_dir: Path):
    agg = {}
    for p in sorted(out_dir.glob('*_H*_s*/summary.json')):
        sm = read_json(p)
        key = f"{sm['dataset']}_H{sm['horizon']}"
        agg.setdefault(key, []).append(sm)
    summary_out = {}
    keys = ['unrouted_frozen', 'unrouted_joint', 'frozen_hard_low', 'frozen_hard_peak',
            'frozen_soft_low', 'frozen_soft_peak', 'e2e_hard_low', 'e2e_hard_peak', 'e2e_soft_peak']
    for key, sms in agg.items():
        summary_out[key] = {}
        for v in keys:
            sub = [sm['results'][v] for sm in sms if v in sm['results']]
            if not sub:
                continue
            summary_out[key][v] = {
                'n_seeds': len(sub),
                'test_mse_mean': float(np.mean([r['test']['mse'] for r in sub])),
                'test_mae_mean': float(np.mean([r['test']['mae'] for r in sub])),
                'mean_gamma': float(np.mean([r.get('mean_gamma', 1.0 if 'hard' in v else 0.0) for r in sub])),
            }
    save_json(out_dir / 'aggregate.json', summary_out)
    print('[Saved]', out_dir / 'aggregate.json', flush=True)


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor, as_completed
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', nargs='+', default=['ETTh1', 'ETTh2', 'Weather'])
    p.add_argument('--horizons', nargs='+', type=int, default=[96, 192])
    p.add_argument('--seeds', nargs='+', type=int, default=[2023, 2024, 2025])
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--out', type=Path, default=ROOT / 'results' / 'spectral_routing_trainable')
    args = p.parse_args()
    n_threads = 2 if args.workers <= 1 else 1
    tasks = []
    for ds in args.datasets:
        for h in args.horizons:
            ds_seeds = [2023] if (ds == 'Weather' and h == 192) else args.seeds
            for s in ds_seeds:
                tasks.append((ds, h, s, args.out, n_threads))
    if args.workers <= 1:
        for t in tasks:
            worker_run(t)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(worker_run, t) for t in tasks]
            for f in as_completed(futs):
                f.result()
    aggregate_routing(args.out)
