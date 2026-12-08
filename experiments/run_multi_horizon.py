"""Multi-horizon (H in {48, 96, 192, 336}) benchmark across 7 datasets and 12+ methods."""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))

from compact_gate import QUARTERS, FusionGate, GatedPredictor, branch_outputs
from dataset_registry import (
    DATASET_SPECS, build_mixlinear, load_windows_ext, param_stats,
    read_json, save_json, silence_mixlinear,
)
from extra_baselines import build_baseline, evaluate_model, train_baseline
from run_attribution_ablation import fit_additive_lbfgs, fit_table_closed_form, train_equal_budget

silence_mixlinear()


def find_archived_backbone(dataset: str, model_name: str, lookback: int, horizon: int, seed: int, bb_root: Path):
    local_dir = bb_root / f'{dataset}_{model_name}_L{lookback}_H{horizon}_s{seed}'
    if (local_dir / 'summary.json').is_file() and (local_dir / 'best.pt').is_file():
        return local_dir
    if lookback == 336 and horizon == 96:
        if dataset in ('ETTh1', 'Weather'):
            if model_name == 'MixLinear':
                cand = ROOT / 'results' / (
                    f'sweep_{dataset}_alpha0.25_H96_L336_s2023' if seed == 2023
                    else f'confirm_{dataset}_MixLinear_96_s{seed}'
                )
            else:
                cand = ROOT / 'results' / (
                    f'full_{dataset}_DLinear_96_s2023' if seed == 2023
                    else f'confirm_{dataset}_DLinear_96_s{seed}'
                )
            if (cand / 'summary.json').is_file() and (cand / 'best.pt').is_file():
                return cand
        if dataset == 'ECL' and model_name == 'MixLinear' and seed == 2023:
            cand = ROOT / 'results' / 'ECL' / 'H96_s2023' / 'backbone'
            if (cand / 'summary.json').is_file() and (cand / 'best.pt').is_file():
                return cand
    return None


def _fit_schedule(dataset: str, horizon: int, sp: dict):
    if dataset == 'ECL':
        return 11, 32, 14, 3
    if dataset in ('ETTm1', 'ETTm2') or (dataset == 'Weather' and horizon != 96):
        return 5, 512, 10, 4
    if dataset == 'Weather' and horizon == 96:
        return 1, 256, 12, 4
    if dataset == 'Exchange':
        return 1, 256, 15, 5
    return 1, sp['batch'], 30, sp['patience']


def train_mixlinear_backbone(dataset: str, horizon: int, seed: int, out_dir: Path,
                             train: torch.Tensor, val: torch.Tensor, test: torch.Tensor,
                             borders, cols, digest, lookback: int = 336, deadline: float = None):
    existing = find_archived_backbone(dataset, 'MixLinear', lookback, horizon, seed, out_dir.parent)
    if existing is not None:
        return existing

    sp = DATASET_SPECS[dataset]
    C = len(cols)
    stride, B, max_epochs, patience = _fit_schedule(dataset, horizon, sp)
    train_fit = train[::stride]
    val_check = val[::2] if C > 100 else val
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_mixlinear(lookback, horizon, C, sp['period'], sp['alpha'], sp['lpf'])
    opt = torch.optim.Adam(model.parameters(), lr=sp['lr'])
    if dataset != 'ECL':
        torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=sp['lr'], epochs=max_epochs, steps_per_epoch=max(1, len(train_fit) // B), pct_start=0.3,
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    ntrain = (len(train_fit) // B) * B
    best_val = float('inf')
    best_epoch = 0
    start_epoch = 1
    ckpt_path = out_dir / 'ckpt_last.pt'
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        best_val = ck['best_val']
        best_epoch = ck['best_epoch']
        start_epoch = ck['epoch'] + 1
        print(f'  [RESUME backbone] {out_dir.name} from epoch {start_epoch}/{max_epochs}', flush=True)
    t0 = time.perf_counter()

    epoch = start_epoch - 1
    for epoch in range(start_epoch, max_epochs + 1):
        model.train()
        rng = torch.Generator().manual_seed(seed + 100003 * epoch)
        for ids in torch.randperm(len(train_fit), generator=rng)[:ntrain].split(B):
            xy = train_fit[ids]
            loss = (model(xy[:, :lookback].contiguous()) - xy[:, lookback:]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        val_m = evaluate_model(model, val_check, lookback, B, collect_channel=False)
        if val_m['mse'] <= best_val:
            best_val = val_m['mse']
            best_epoch = epoch
            torch.save(model.state_dict(), out_dir / 'best.pt')
        decay_start = 5 if dataset == 'ECL' else 3
        opt.param_groups[0]['lr'] = sp['lr'] * (0.8 ** max(0, epoch - decay_start))
        if dataset in ('ECL', 'Weather', 'ETTm1', 'ETTm2') or deadline is not None:
            torch.save({'epoch': epoch, 'model': model.state_dict(), 'opt': opt.state_dict(),
                        'best_val': best_val, 'best_epoch': best_epoch}, ckpt_path)
            if dataset == 'ECL':
                print(f'  [ECL backbone] {out_dir.name} ep={epoch}/{max_epochs} val={val_m["mse"]:.5f} best={best_val:.5f}', flush=True)
        if epoch - best_epoch >= patience:
            break
        if deadline is not None and time.perf_counter() > deadline and epoch < max_epochs:
            print(f'[BUDGET_PAUSE] backbone {out_dir.name} at epoch {epoch}/{max_epochs}', flush=True)
            return None

    model.load_state_dict(torch.load(out_dir / 'best.pt', map_location='cpu', weights_only=True))
    if C > 100:
        best_val = evaluate_model(model, val, lookback, B, collect_channel=False)['mse']
    test_m = evaluate_model(model, test, lookback, B, collect_channel=True)
    cfg = {
        'protocol': 'comparison', 'dataset': dataset, 'model': 'MixLinear',
        'lookback': lookback, 'horizon': horizon, 'seed': seed,
        'period': sp['period'], 'alpha': sp['alpha'], 'lpf': sp['lpf'],
        'batch': B, 'lr': sp['lr'], 'patience': patience, 'train_stride': stride,
    }
    summary = {
        'config': cfg, 'borders': borders, 'origin_counts': [len(train), len(val), len(test)],
        'columns': cols, 'data_sha256': digest, 'parameters': param_stats(model),
        'epochs_run': epoch, 'best_epoch': best_epoch, 'best_val_mse': float(best_val),
        'test': test_m, 'elapsed_seconds': round(time.perf_counter() - t0, 2),
    }
    save_json(out_dir / 'config.json', summary)
    save_json(out_dir / 'summary.json', summary)
    if ckpt_path.is_file():
        ckpt_path.unlink()
    return out_dir


@torch.no_grad()
def fit_ramp_gate(backbone, windows, lookback, horizon, channels, default_alpha, batch_size):
    u = torch.linspace(0.0, 1.0, horizon, dtype=torch.float64)[:, None]
    A = torch.zeros(channels, dtype=torch.float64)
    B = torch.zeros(channels, dtype=torch.float64)
    C = torch.zeros(channels, dtype=torch.float64)
    P = torch.zeros(channels, dtype=torch.float64)
    Q = torch.zeros(channels, dtype=torch.float64)
    eff_bs = max(batch_size, 256 if channels > 100 else 1024)
    for xy in windows.split(eff_bs):
        t, f = branch_outputs(backbone, xy[:, :lookback].contiguous())
        d = (t - f).double()
        r = (xy[:, lookback:] - f).double()
        s = d.square().sum(0)
        p = (d * r).sum(0)
        A += (s * (1.0 - u) ** 2).sum(0)
        B += (s * u * (1.0 - u)).sum(0)
        C += (s * u ** 2).sum(0)
        P += (p * (1.0 - u)).sum(0)
        Q += (p * u).sum(0)
    end = torch.full_like(P, default_alpha)
    for _ in range(100):
        start = ((P - B * end) / A.clamp_min(1e-12)).clamp(0.0, 1.0)
        end = ((Q - B * start) / C.clamp_min(1e-12)).clamp(0.0, 1.0)
    ramp = ((1.0 - u) * start + u * end).float()
    return ramp, start.float(), end.float()


class RampPredictor(torch.nn.Module):
    def __init__(self, backbone, ramp_alpha):
        super().__init__()
        self.backbone = backbone
        self.register_buffer('ramp_alpha', ramp_alpha.unsqueeze(0))

    def forward(self, x):
        t, f = branch_outputs(self.backbone, x)
        return f + (t - f) * self.ramp_alpha


def run_cell(dataset: str, horizon: int, seed: int, suite_dir: Path, lookback: int = 336,
             threads: int = 2, deadline: float = None):
    torch.set_num_threads(threads)
    warnings.filterwarnings('ignore', message='Complex modules are a new feature')
    warnings.filterwarnings('ignore', message='Casting complex values to real')

    cell_dir = suite_dir / 'cells' / f'{dataset}_H{horizon}_s{seed}'
    if (cell_dir / 'summary.json').is_file():
        print(f'[SKIP] {cell_dir.name}', flush=True)
        return read_json(cell_dir / 'summary.json')

    t_cell = time.perf_counter()
    sp = DATASET_SPECS[dataset]
    train_stride, B_fit, _, _ = _fit_schedule(dataset, horizon, sp)
    B = sp['batch']
    (train, val, test), borders, cols, digest = load_windows_ext(dataset, lookback, horizon, 'comparison')
    train_fit = train[::train_stride]
    C = len(cols)
    bb_root = suite_dir / 'backbones'

    # 1. MixLinear backbone
    mix_bb_target = bb_root / f'{dataset}_MixLinear_L{lookback}_H{horizon}_s{seed}'
    mix_bb_dir = train_mixlinear_backbone(
        dataset, horizon, seed, mix_bb_target, train, val, test, borders, cols, digest,
        lookback=lookback, deadline=deadline,
    )
    if mix_bb_dir is None:
        return None
    mix_meta = read_json(mix_bb_dir / 'summary.json')
    cfg = mix_meta['config']
    alpha0 = cfg['alpha']
    base_weights = torch.load(mix_bb_dir / 'best.pt', map_location='cpu', weights_only=True)

    def new_mix(requires_grad=False):
        m = build_mixlinear(lookback, horizon, C, cfg['period'], alpha0, cfg['lpf'])
        m.load_state_dict(base_weights)
        m.requires_grad_(requires_grad)
        return m

    cell_dir.mkdir(parents=True, exist_ok=True)
    partial_path = cell_dir / 'partial.json'
    methods = read_json(partial_path) if partial_path.is_file() else {}

    def save_partial():
        save_json(partial_path, methods)

    def budget_hit():
        if deadline is not None and time.perf_counter() > deadline:
            save_partial()
            print(f'[BUDGET_PAUSE] {cell_dir.name} ({len(methods)} methods saved)', flush=True)
            return True
        return False

    m_fixed = new_mix(False)

    # 2. MixLinear_Fixed
    if 'MixLinear_Fixed' not in methods:
        val_fixed = evaluate_model(m_fixed, val, lookback, B, collect_channel=False)
        test_fixed = evaluate_model(m_fixed, test, lookback, B, collect_channel=True)
        methods['MixLinear_Fixed'] = {
            'val_mse': val_fixed['mse'], 'test': test_fixed,
            'parameters': param_stats(m_fixed), 'backbone_dir': str(mix_bb_dir.relative_to(ROOT)),
        }
        save_partial()
        if budget_hit():
            return None

    # 3. MixLinear_FrozenTable
    table_alpha = None
    if 'MixLinear_FrozenTable' not in methods:
        table_alpha = fit_table_closed_form(m_fixed, train_fit, lookback, horizon, C, alpha0, B_fit)
        g_tbl = FusionGate('table', C, alpha0)
        with torch.no_grad():
            g_tbl.logits.copy_(torch.logit(table_alpha, eps=0.005))
        m_ftbl = GatedPredictor(new_mix(False), g_tbl, freeze_backbone=True)
        methods['MixLinear_FrozenTable'] = {
            'val_mse': evaluate_model(m_ftbl, val, lookback, B, collect_channel=False)['mse'],
            'test': evaluate_model(m_ftbl, test, lookback, B, collect_channel=True),
            'parameters': param_stats(m_ftbl),
            'table_alpha': table_alpha.tolist(),
        }
        save_partial()
        if budget_hit():
            return None
    else:
        table_alpha = torch.tensor(methods['MixLinear_FrozenTable']['table_alpha'], dtype=torch.float32)

    # 4. MixLinear_FrozenCompact
    g_add = None
    if 'MixLinear_FrozenCompact' not in methods or 'MixLinear_JointCompact' not in methods:
        g_add = fit_additive_lbfgs(m_fixed, train_fit, lookback, horizon, C, alpha0, B_fit)
    if 'MixLinear_FrozenCompact' not in methods:
        m_fcmp = GatedPredictor(new_mix(False), g_add, freeze_backbone=True)
        methods['MixLinear_FrozenCompact'] = {
            'val_mse': evaluate_model(m_fcmp, val, lookback, B, collect_channel=False)['mse'],
            'test': evaluate_model(m_fcmp, test, lookback, B, collect_channel=True),
            'parameters': param_stats(m_fcmp),
        }
        save_partial()
        if budget_hit():
            return None

    # 5. MixLinear_Ramp
    if 'MixLinear_Ramp' not in methods:
        ramp_alpha, ramp_start, ramp_end = fit_ramp_gate(m_fixed, train_fit, lookback, horizon, C, alpha0, B_fit)
        m_ramp = RampPredictor(new_mix(False), ramp_alpha)
        methods['MixLinear_Ramp'] = {
            'val_mse': evaluate_model(m_ramp, val, lookback, B, collect_channel=False)['mse'],
            'test': evaluate_model(m_ramp, test, lookback, B, collect_channel=True),
            'parameters': {'numel': param_stats(m_fixed)['numel'] + 2 * C,
                           'real_scalars': param_stats(m_fixed)['real_scalars'] + 2 * C,
                           'weight_bytes': param_stats(m_fixed)['weight_bytes'] + 8 * C},
        }
        save_partial()
        if budget_hit():
            return None

    # 6. MixLinear_JointTable
    if 'MixLinear_JointTable' not in methods:
        g_jt = FusionGate('table', C, alpha0)
        with torch.no_grad():
            g_jt.logits.copy_(torch.logit(table_alpha, eps=0.005))
        m_jt = GatedPredictor(new_mix(True), g_jt, freeze_backbone=False)
        ti_jt = train_equal_budget(
            m_jt, train_fit, val, lookback, B_fit, seed,
            [{'params': m_jt.backbone.parameters(), 'lr': 0.001}, {'params': m_jt.gate.parameters(), 'lr': 0.01}],
        )
        torch.save(m_jt.state_dict(), cell_dir / 'joint_table.pt')
        methods['MixLinear_JointTable'] = {
            'val_mse': ti_jt['best_val_mse'],
            'best_epoch': ti_jt['best_epoch'],
            'test': evaluate_model(m_jt, test, lookback, B, collect_channel=True),
            'parameters': param_stats(m_jt),
            'joint_table_alpha': m_jt.gate().detach().squeeze(0).tolist(),
        }
        save_partial()
        if budget_hit():
            return None

    # 7. MixLinear_JointCompact
    if 'MixLinear_JointCompact' not in methods:
        g_jc = FusionGate('additive', C, alpha0)
        g_jc.load_state_dict(g_add.state_dict())
        m_jc = GatedPredictor(new_mix(True), g_jc, freeze_backbone=False)
        ti_jc = train_equal_budget(
            m_jc, train_fit, val, lookback, B_fit, seed,
            [{'params': m_jc.backbone.parameters(), 'lr': 0.001}, {'params': m_jc.gate.parameters(), 'lr': 0.01}],
        )
        methods['MixLinear_JointCompact'] = {
            'val_mse': ti_jc['best_val_mse'],
            'best_epoch': ti_jc['best_epoch'],
            'test': evaluate_model(m_jc, test, lookback, B, collect_channel=True),
            'parameters': param_stats(m_jc),
        }
        save_partial()
        if budget_hit():
            return None

    # 8. MixLinear_ValSelected (strictly select by val_mse among MixLinear variants)
    candidates = ['MixLinear_Fixed', 'MixLinear_FrozenTable', 'MixLinear_FrozenCompact',
                  'MixLinear_Ramp', 'MixLinear_JointTable', 'MixLinear_JointCompact']
    val_winner = min(candidates, key=lambda k: methods[k]['val_mse'])
    if 'MixLinear_ValSelected' not in methods:
        methods['MixLinear_ValSelected'] = {
            'selected_variant': val_winner,
            'val_mse': methods[val_winner]['val_mse'],
            'test': methods[val_winner]['test'],
            'parameters': methods[val_winner]['parameters'],
        }
        save_partial()

    # 9-14. Baselines
    for bname in ('RepeatLast', 'SeasonalNaive', 'NLinear', 'RLinear', 'DLinear', 'FITSLinear'):
        if bname in methods:
            continue
        if bname == 'DLinear':
            dl_dir = find_archived_backbone(dataset, 'DLinear', lookback, horizon, seed, bb_root)
            if dl_dir is not None:
                dl_meta = read_json(dl_dir / 'summary.json')
                dl_mod = build_baseline('DLinear', lookback, horizon, C)
                dl_mod.load_state_dict(torch.load(dl_dir / 'best.pt', map_location='cpu', weights_only=True))
                val_dl = evaluate_model(dl_mod, val, lookback, B, collect_channel=False)
                test_dl = evaluate_model(dl_mod, test, lookback, B, collect_channel=True)
                methods['DLinear'] = {
                    'val_mse': val_dl['mse'], 'test': test_dl,
                    'parameters': param_stats(dl_mod),
                    'best_epoch': dl_meta.get('best_epoch'),
                    'backbone_dir': str(dl_dir.relative_to(ROOT)),
                }
                save_partial()
                continue
        bmod = build_baseline(bname, lookback, horizon, C, sp['seasonal_period'])
        dl_save = None
        if bname == 'DLinear':
            dl_out = bb_root / f'{dataset}_DLinear_L{lookback}_H{horizon}_s{seed}'
            dl_out.mkdir(parents=True, exist_ok=True)
            dl_save = str(dl_out / 'best.pt')
        bres = train_baseline(bname, bmod, train_fit, val, test, lookback, B_fit, seed, save_pt=dl_save)
        if bname == 'DLinear':
            save_json(dl_out / 'summary.json', {
                'config': {'protocol': 'comparison', 'dataset': dataset, 'model': 'DLinear',
                           'lookback': lookback, 'horizon': horizon, 'seed': seed, 'batch': B_fit, 'train_stride': train_stride},
                'borders': borders, 'columns': cols, 'best_epoch': bres['best_epoch'],
                'best_val_mse': bres['best_val_mse'], 'test': bres['test'],
            })
        methods[bname] = {
            'val_mse': bres['best_val_mse'],
            'best_epoch': bres['best_epoch'],
            'test': bres['test'],
            'parameters': bres['parameters'],
        }
        save_partial()
        if budget_hit():
            return None

    summary = {
        'dataset': dataset, 'lookback': lookback, 'horizon': horizon, 'seed': seed,
        'borders': borders, 'origin_counts': [len(train), len(val), len(test)],
        'train_stride': train_stride,
        'columns': cols, 'data_sha256': digest, 'val_winner': val_winner,
        'elapsed_seconds': round(time.perf_counter() - t_cell, 2),
        'methods': methods,
    }
    save_json(cell_dir / 'summary.json', summary)
    if partial_path.is_file():
        partial_path.unlink()
    print(
        f'[DONE] {dataset} H={horizon} s={seed} ({summary["elapsed_seconds"]:.1f}s) '
        f'Fixed={methods["MixLinear_Fixed"]["test"]["mse"]:.5f} '
        f'JointTbl={methods["MixLinear_JointTable"]["test"]["mse"]:.5f} '
        f'DLin={methods["DLinear"]["test"]["mse"]:.5f} '
        f'FITS={methods["FITSLinear"]["test"]["mse"]:.5f}',
        flush=True,
    )
    return summary


def build_leaderboard(suite_dir: Path, datasets, horizons, seeds):
    board = {'datasets': {}, 'overall': {}}
    all_methods = [
        'RepeatLast', 'SeasonalNaive', 'NLinear', 'RLinear', 'DLinear', 'FITSLinear',
        'MixLinear_Fixed', 'MixLinear_FrozenTable', 'MixLinear_FrozenCompact',
        'MixLinear_Ramp', 'MixLinear_JointTable', 'MixLinear_JointCompact', 'MixLinear_ValSelected',
    ]
    for ds in datasets:
        ds_entry = {'horizons': {}, 'avg_4h': {}}
        for h in horizons:
            cell_summaries = []
            for s in seeds:
                p = suite_dir / 'cells' / f'{ds}_H{h}_s{s}' / 'summary.json'
                if p.is_file():
                    cell_summaries.append(read_json(p))
            if not cell_summaries:
                continue
            h_entry = {'seeds': [c['seed'] for c in cell_summaries], 'methods': {}}
            for m in all_methods:
                mses = [c['methods'][m]['test']['mse'] for c in cell_summaries]
                maes = [c['methods'][m]['test']['mae'] for c in cell_summaries]
                h_entry['methods'][m] = {
                    'mse_mean': float(np.mean(mses)),
                    'mse_std': float(np.std(mses, ddof=1)) if len(mses) > 1 else 0.0,
                    'mae_mean': float(np.mean(maes)),
                    'mae_std': float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
                    'params': cell_summaries[0]['methods'][m]['parameters'],
                }
            ds_entry['horizons'][str(h)] = h_entry
        # 4-horizon average
        avail_h = sorted(ds_entry['horizons'].keys(), key=int)
        if avail_h:
            for m in all_methods:
                mses_h = [ds_entry['horizons'][h]['methods'][m]['mse_mean'] for h in avail_h]
                maes_h = [ds_entry['horizons'][h]['methods'][m]['mae_mean'] for h in avail_h]
                ds_entry['avg_4h'][m] = {
                    'mse_mean': float(np.mean(mses_h)),
                    'mae_mean': float(np.mean(maes_h)),
                }
            board['datasets'][ds] = ds_entry
    save_json(suite_dir / 'leaderboard.json', board)
    print('[Saved]', suite_dir / 'leaderboard.json', flush=True)


def worker_job(args_tuple):
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    ds, h, s, suite_dir, lookback, threads = args_tuple
    run_cell(ds, h, s, suite_dir, lookback=lookback, threads=threads)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', choices=['main', 'extended', 'ecl'], required=True)
    p.add_argument('--datasets', nargs='+')
    p.add_argument('--horizons', nargs='+', type=int, default=[48, 96, 192, 336])
    p.add_argument('--seeds', nargs='+', type=int, default=[2023, 2024, 2025])
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--max-seconds', type=float, default=450.0)
    args = p.parse_args()

    if args.suite == 'main':
        datasets = args.datasets or ['ETTh1', 'ETTh2', 'Weather']
        suite_dir = ROOT / 'results' / 'multi_horizon_benchmark'
        full_suite_ds = ['ETTh1', 'ETTh2', 'Weather']
    elif args.suite == 'extended':
        datasets = args.datasets or ['ETTm1', 'ETTm2', 'Exchange']
        suite_dir = ROOT / 'results' / 'extended_datasets'
        full_suite_ds = ['ETTm1', 'ETTm2', 'Exchange', 'ECL']
    else:
        datasets = args.datasets or ['ECL']
        suite_dir = ROOT / 'results' / 'extended_datasets'
        full_suite_ds = ['ETTm1', 'ETTm2', 'Exchange', 'ECL']

    deadline = (time.perf_counter() + args.max_seconds) if args.max_seconds > 0 else None
    jobs = [(ds, h, s, suite_dir, 336, args.threads) for ds in datasets for h in args.horizons for s in args.seeds]
    if args.workers <= 1 or 'ECL' in datasets:
        for job in jobs:
            res = run_cell(*job[:5], threads=2 if job[0] == 'ECL' else args.threads, deadline=deadline)
            if res is None:
                break
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(worker_job, job) for job in jobs]
            for fut in as_completed(futs):
                fut.result()

    build_leaderboard(suite_dir, full_suite_ds, [48, 96, 192, 336], [2023, 2024, 2025])
