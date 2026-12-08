"""Controlled attribution ablation: isolate why joint fine-tuning helps MixLinear + gating."""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))

from compact_gate import QUARTERS, FusionGate, GatedPredictor, branch_outputs
from dataset_registry import (
    DATASET_SPECS, bootstrap_delta, build_mixlinear, load_windows_ext,
    read_json, save_json, sha256_file, silence_mixlinear,
)
from extra_baselines import evaluate_model

silence_mixlinear()


@torch.no_grad()
def fit_table_closed_form(backbone, windows, lookback, horizon, channels, default_alpha, batch_size):
    num = torch.zeros(QUARTERS, channels, dtype=torch.float64)
    den = torch.zeros(QUARTERS, channels, dtype=torch.float64)
    eff_bs = max(batch_size, 256 if channels > 100 else 1024)
    for xy in windows.split(eff_bs):
        x = xy[:, :lookback].contiguous()
        t, f = branch_outputs(backbone, x)
        d = (t - f).unflatten(1, (QUARTERS, horizon // QUARTERS)).double()
        r = (xy[:, lookback:] - f).unflatten(1, (QUARTERS, horizon // QUARTERS)).double()
        num += (d * r).sum(dim=(0, 2))
        den += d.square().sum(dim=(0, 2))
    return torch.where(den > 1e-12, (num / den.clamp_min(1e-12)).clamp(0.0, 1.0), default_alpha).float()


@torch.no_grad()
def fit_additive_lbfgs(backbone, windows, lookback, horizon, channels, default_alpha, batch_size):
    sq_list, cr_list = [], []
    constant = 0.0
    eff_bs = max(batch_size, 256 if channels > 100 else 1024)
    for xy in windows.split(eff_bs):
        x = xy[:, :lookback].contiguous()
        t, f = branch_outputs(backbone, x)
        d = (t - f).unflatten(1, (QUARTERS, horizon // QUARTERS)).double()
        r = (xy[:, lookback:] - f).unflatten(1, (QUARTERS, horizon // QUARTERS)).double()
        sq_list.append(d.square().sum(2))
        cr_list.append((d * r).sum(2))
        constant += r.square().sum().item()
    sq = torch.cat(sq_list).sum(0, keepdim=True)
    cr = torch.cat(cr_list).sum(0, keepdim=True)
    count = len(windows) * horizon * channels
    gate = FusionGate('additive', channels, default_alpha).double()
    opt = torch.optim.LBFGS(
        gate.parameters(), lr=1.0, max_iter=50, max_eval=75,
        tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn='strong_wolfe',
    )

    def closure():
        opt.zero_grad()
        a = gate(None)
        loss = ((sq * a - 2.0 * cr) * a).sum() / count
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    return gate.float()


def train_equal_budget(model, train, val, lookback, batch, seed, params_groups, max_epochs=8, patience=3):
    is_large_c = train.shape[-1] > 100
    if is_large_c:
        max_epochs = min(max_epochs, 5)
        patience = min(patience, 2)
    val_check = val[::2] if is_large_c else val
    opt = torch.optim.Adam(params_groups)
    n = (len(train) // batch) * batch
    best_val = float('inf')
    best_epoch = 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    history = []
    t0 = time.perf_counter()

    for epoch in range(max_epochs + 1):
        loss_sum = 0.0
        if epoch > 0:
            model.train()
            gen = torch.Generator().manual_seed(seed + 223_117 * epoch)
            for ids in torch.randperm(len(train), generator=gen)[:n].split(batch):
                xy = train[ids]
                pred = model(xy[:, :lookback].contiguous())
                loss = (pred - xy[:, lookback:]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                loss_sum += loss.detach().item()
        val_m = evaluate_model(model, val_check, lookback, batch, collect_channel=False)
        row = {
            'epoch': epoch,
            'train_mse': loss_sum / (n // batch) if epoch > 0 else None,
            'val_mse': val_m['mse'],
        }
        history.append(row)
        if val_m['mse'] < best_val:
            best_val = val_m['mse']
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    if is_large_c:
        best_val = evaluate_model(model, val, lookback, batch, collect_channel=False)['mse']
    return {
        'best_epoch': best_epoch,
        'best_val_mse': float(best_val),
        'epochs': history,
        'elapsed_seconds': round(time.perf_counter() - t0, 2),
    }


def locate_backbone(dataset: str, seed: int):
    if dataset in ('ETTh1', 'Weather'):
        if seed == 2023:
            cand = ROOT / 'results' / f'sweep_{dataset}_alpha0.25_H96_L336_s2023'
        else:
            cand = ROOT / 'results' / f'confirm_{dataset}_MixLinear_96_s{seed}'
        if (cand / 'best.pt').is_file():
            return cand
    cand2 = ROOT / 'results' / 'multi_horizon_benchmark' / 'backbones' / f'{dataset}_MixLinear_L336_H96_s{seed}'
    if (cand2 / 'best.pt').is_file():
        return cand2
    raise FileNotFoundError(f'Missing MixLinear L336 H96 backbone for {dataset} seed={seed}')


def run_one(dataset: str, seed: int, out_dir: Path):
    job_dir = out_dir / f'{dataset}_s{seed}'
    if (job_dir / 'summary.json').is_file():
        print(f'[SKIP] {job_dir.name} already exists', flush=True)
        return read_json(job_dir / 'summary.json')

    bb_dir = locate_backbone(dataset, seed)
    bb_summary = read_json(bb_dir / 'summary.json')
    cfg = bb_summary['config']
    L, H, B = cfg['lookback'], cfg['horizon'], cfg['batch']
    alpha0 = cfg['alpha']
    (train, val, test), borders, cols, digest = load_windows_ext(dataset, L, H, 'comparison')
    C = len(cols)
    base_weights = torch.load(bb_dir / 'best.pt', map_location='cpu', weights_only=True)

    def fresh_backbone(requires_grad=True):
        m = build_mixlinear(L, H, C, cfg['period'], alpha0, cfg['lpf'])
        m.load_state_dict(base_weights)
        m.requires_grad_(requires_grad)
        return m

    # Fit static gates once on train
    bb_frozen = fresh_backbone(requires_grad=False).eval()
    table_alpha = fit_table_closed_form(bb_frozen, train, L, H, C, alpha0, B)
    add_gate_fitted = fit_additive_lbfgs(bb_frozen, train, L, H, C, alpha0, B)

    job_dir.mkdir(parents=True, exist_ok=True)
    partial_json = job_dir / 'partial.json'
    partial_npz = job_dir / 'partial_traces.npz'
    variants = read_json(partial_json) if partial_json.is_file() else {}
    traces = {}
    if partial_npz.is_file():
        with np.load(partial_npz) as cache:
            traces = {k: cache[k] for k in cache.files}

    def done_var(name):
        return name in variants and name in traces

    def record(name, model, train_info):
        val_m = evaluate_model(model, val, L, B, collect_channel=False)
        test_m, tr = evaluate_model(model, test, L, B, collect_channel=True, collect_trace=True)
        variants[name] = {
            'train_info': train_info,
            'val': val_m,
            'test': test_m,
        }
        traces[name] = tr
        save_json(partial_json, variants)
        np.savez_compressed(partial_npz, **traces)
        print(f'  {dataset} s{seed} {name:26s} ep={train_info["best_epoch"]} val={val_m["mse"]:.6f} test={test_m["mse"]:.6f}', flush=True)

    # 1. fixed_frozen
    if not done_var('fixed_frozen'):
        record('fixed_frozen', fresh_backbone(False), {'best_epoch': 0, 'best_val_mse': bb_summary.get('best_val_mse'), 'epochs': [], 'elapsed_seconds': 0.0})

    # 2. fixed_backbone_ft
    if not done_var('fixed_backbone_ft'):
        m_fixed_ft = fresh_backbone(True)
        ti = train_equal_budget(m_fixed_ft, train, val, L, B, seed, [{'params': m_fixed_ft.parameters(), 'lr': 0.001}])
        record('fixed_backbone_ft', m_fixed_ft, ti)

    # 3. table_frozen
    if not done_var('table_frozen'):
        g_tbl = FusionGate('table', C, alpha0)
        with torch.no_grad():
            g_tbl.logits.copy_(torch.logit(table_alpha, eps=0.005))
        m_tbl_frozen = GatedPredictor(fresh_backbone(False), g_tbl, freeze_backbone=True)
        record('table_frozen', m_tbl_frozen, {'best_epoch': 0, 'epochs': [], 'elapsed_seconds': 0.0})

    # 4. additive_frozen
    if not done_var('additive_frozen'):
        g_add = FusionGate('additive', C, alpha0)
        g_add.load_state_dict(add_gate_fitted.state_dict())
        m_add_frozen = GatedPredictor(fresh_backbone(False), g_add, freeze_backbone=True)
        record('additive_frozen', m_add_frozen, {'best_epoch': 0, 'epochs': [], 'elapsed_seconds': 0.0})

    # 5. gate_sgd_from_init
    if not done_var('gate_sgd_from_init'):
        g_sgd0 = FusionGate('table', C, alpha0)
        m_sgd0 = GatedPredictor(fresh_backbone(False), g_sgd0, freeze_backbone=True)
        ti = train_equal_budget(m_sgd0, train, val, L, B, seed, [{'params': m_sgd0.gate.parameters(), 'lr': 0.01}])
        record('gate_sgd_from_init', m_sgd0, ti)

    # 6. gate_sgd_from_closed
    if not done_var('gate_sgd_from_closed'):
        g_sgd1 = FusionGate('table', C, alpha0)
        with torch.no_grad():
            g_sgd1.logits.copy_(torch.logit(table_alpha, eps=0.005))
        m_sgd1 = GatedPredictor(fresh_backbone(False), g_sgd1, freeze_backbone=True)
        ti = train_equal_budget(m_sgd1, train, val, L, B, seed, [{'params': m_sgd1.gate.parameters(), 'lr': 0.01}])
        record('gate_sgd_from_closed', m_sgd1, ti)

    # 7. backbone_only_locked_gate
    if not done_var('backbone_only_locked_gate'):
        g_locked = FusionGate('table', C, alpha0)
        with torch.no_grad():
            g_locked.logits.copy_(torch.logit(table_alpha, eps=0.005))
        g_locked.requires_grad_(False)
        m_bb_locked = GatedPredictor(fresh_backbone(True), g_locked, freeze_backbone=False)
        ti = train_equal_budget(m_bb_locked, train, val, L, B, seed, [{'params': m_bb_locked.backbone.parameters(), 'lr': 0.001}])
        record('backbone_only_locked_gate', m_bb_locked, ti)

    # 8. joint_table
    if not done_var('joint_table'):
        g_jt = FusionGate('table', C, alpha0)
        with torch.no_grad():
            g_jt.logits.copy_(torch.logit(table_alpha, eps=0.005))
        m_jt = GatedPredictor(fresh_backbone(True), g_jt, freeze_backbone=False)
        ti = train_equal_budget(
            m_jt, train, val, L, B, seed,
            [{'params': m_jt.backbone.parameters(), 'lr': 0.001}, {'params': m_jt.gate.parameters(), 'lr': 0.01}],
        )
        record('joint_table', m_jt, ti)

    # 9. joint_additive
    if not done_var('joint_additive'):
        g_ja = FusionGate('additive', C, alpha0)
        g_ja.load_state_dict(add_gate_fitted.state_dict())
        m_ja = GatedPredictor(fresh_backbone(True), g_ja, freeze_backbone=False)
        ti = train_equal_budget(
            m_ja, train, val, L, B, seed,
            [{'params': m_ja.backbone.parameters(), 'lr': 0.001}, {'params': m_ja.gate.parameters(), 'lr': 0.01}],
        )
        record('joint_additive', m_ja, ti)

    widths = [H, 7 * (144 if dataset == 'Weather' else 24)]
    pairs = [
        ('fixed_backbone_ft', 'fixed_frozen'),
        ('table_frozen', 'fixed_frozen'),
        ('backbone_only_locked_gate', 'table_frozen'),
        ('joint_table', 'backbone_only_locked_gate'),
        ('joint_table', 'table_frozen'),
        ('joint_table', 'fixed_frozen'),
        ('joint_table', 'fixed_backbone_ft'),
    ]
    paired_ci = {}
    for cand, ref in pairs:
        delta = traces[cand] - traces[ref]
        paired_ci[f'{cand}_minus_{ref}'] = {
            'mean': float(delta.mean()),
            'ci95': {str(w): bootstrap_delta(delta, w) for w in widths},
        }

    np.savez_compressed(job_dir / 'origin_mse.npz', **traces)
    summary = {
        'dataset': dataset,
        'seed': seed,
        'lookback': L,
        'horizon': H,
        'backbone': bb_dir.name,
        'backbone_sha256': sha256_file(bb_dir / 'best.pt'),
        'data_sha256': digest,
        'borders': borders,
        'columns': cols,
        'variants': variants,
        'paired_ci95': paired_ci,
    }
    save_json(job_dir / 'summary.json', summary)
    for tmpf in (partial_json, partial_npz):
        if tmpf.is_file():
            tmpf.unlink()
    return summary


def aggregate(out_dir: Path, datasets=('Weather', 'ETTh1', 'ETTh2'), seeds=(2023, 2024, 2025)):
    agg = {}
    for ds in datasets:
        paths = [out_dir / f'{ds}_s{s}' / 'summary.json' for s in seeds]
        if not all(p.is_file() for p in paths):
            continue
        summaries = [read_json(p) for p in paths]
        variant_names = list(summaries[0]['variants'].keys())
        ds_agg = {'variants': {}, 'decomposition': {}, 'paired_seed_mean_ci95': {}}
        for v in variant_names:
            mses = [sm['variants'][v]['test']['mse'] for sm in summaries]
            maes = [sm['variants'][v]['test']['mae'] for sm in summaries]
            vals = [sm['variants'][v]['val']['mse'] for sm in summaries]
            ds_agg['variants'][v] = {
                'test_mse_mean': float(np.mean(mses)),
                'test_mse_std': float(np.std(mses, ddof=1)),
                'test_mae_mean': float(np.mean(maes)),
                'test_mae_std': float(np.std(maes, ddof=1)),
                'val_mse_mean': float(np.mean(vals)),
                'per_seed_test_mse': dict(zip(map(str, seeds), mses)),
            }
        # Paired origin-level mean across 3 seeds
        traces_list = [np.load(out_dir / f'{ds}_s{s}' / 'origin_mse.npz') for s in seeds]
        H = summaries[0]['horizon']
        widths = [H, 7 * (144 if ds == 'Weather' else 24)]
        pairs = [
            ('fixed_backbone_ft', 'fixed_frozen'),
            ('table_frozen', 'fixed_frozen'),
            ('backbone_only_locked_gate', 'table_frozen'),
            ('joint_table', 'backbone_only_locked_gate'),
            ('joint_table', 'table_frozen'),
            ('joint_table', 'fixed_frozen'),
            ('joint_table', 'fixed_backbone_ft'),
        ]
        for cand, ref in pairs:
            mean_delta = np.mean([tr[cand] - tr[ref] for tr in traces_list], axis=0)
            ds_agg['paired_seed_mean_ci95'][f'{cand}_minus_{ref}'] = {
                'mean': float(mean_delta.mean()),
                'ci95': {str(w): bootstrap_delta(mean_delta, w) for w in widths},
            }
        # Attribution shares relative to total gain (fixed_frozen -> joint_table)
        f0 = ds_agg['variants']['fixed_frozen']['test_mse_mean']
        t_frz = ds_agg['variants']['table_frozen']['test_mse_mean']
        bb_lck = ds_agg['variants']['backbone_only_locked_gate']['test_mse_mean']
        jt = ds_agg['variants']['joint_table']['test_mse_mean']
        tot = f0 - jt
        ds_agg['decomposition'] = {
            'total_gain': float(tot),
            'static_gate_gain': float(f0 - t_frz),
            'backbone_adapting_to_locked_gate_gain': float(t_frz - bb_lck),
            'gate_backbone_coadapt_gain': float(bb_lck - jt),
            'pure_backbone_ft_without_gate_gain': float(f0 - ds_agg['variants']['fixed_backbone_ft']['test_mse_mean']),
            'share_static_gate': float((f0 - t_frz) / tot) if abs(tot) > 1e-12 else 0.0,
            'share_backbone_adapting': float((t_frz - bb_lck) / tot) if abs(tot) > 1e-12 else 0.0,
            'share_gate_coadapt': float((bb_lck - jt) / tot) if abs(tot) > 1e-12 else 0.0,
        }
        agg[ds] = ds_agg
    save_json(out_dir / 'aggregate.json', agg)
    print('[Saved]', out_dir / 'aggregate.json', flush=True)


def _worker(task):
    ds, s, out_dir, threads = task
    os.environ['OMP_NUM_THREADS'] = str(threads)
    os.environ['MKL_NUM_THREADS'] = str(threads)
    torch.set_num_threads(threads)
    warnings.filterwarnings('ignore', message='Complex modules are a new feature')
    run_one(ds, s, out_dir)


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor, as_completed
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', default=['Weather', 'ETTh1', 'ETTh2'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[2023, 2024, 2025])
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--out', type=Path, default=ROOT / 'results' / 'attribution_ablation')
    args = parser.parse_args()
    tasks = [(ds, s, args.out, args.threads) for ds in args.datasets for s in args.seeds]
    if args.workers <= 1:
        for t in tasks:
            _worker(t)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker, t) for t in tasks]
            for f in as_completed(futs):
                f.result()
    aggregate(args.out, ('Weather', 'ETTh1', 'ETTh2'), (2023, 2024, 2025))
