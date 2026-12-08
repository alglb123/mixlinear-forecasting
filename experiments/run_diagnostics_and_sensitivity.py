"""Phase 4 diagnostics: gate granularity Pareto, physics correlation, protocol/L cross, -9999 hygiene, P x lpf grid, CPU benchmark."""
import argparse
import math
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))

from compact_gate import QUARTERS, FusionGate, GatedPredictor, branch_outputs, history_features
from dataset_registry import (
    DATASET_SPECS, OFFICIAL_PRESETS, build_mixlinear, load_raw, load_windows_ext,
    param_stats, read_json, save_json, silence_mixlinear, split_borders,
)
from extra_baselines import build_baseline, evaluate_model, train_baseline
from run_attribution_ablation import fit_table_closed_form, locate_backbone, train_equal_budget
from run_multi_horizon import find_archived_backbone, fit_ramp_gate, RampPredictor, train_mixlinear_backbone
from run_trainable_spectral_route import SoftRoutedMixLinear

silence_mixlinear()


class FlexibleGate(torch.nn.Module):
    """Generalized static gate supporting global(1), Q(only steps), channel(C), additive(C+Q), table(Q*C)."""
    def __init__(self, mode: str, q: int, channels: int, initial_alpha: float):
        super().__init__()
        self.mode = mode
        self.q = q
        self.channels = channels
        logit = math.log(initial_alpha / (1.0 - initial_alpha))
        if mode == 'global':
            self.w = torch.nn.Parameter(torch.tensor([logit]))
        elif mode == 'quarter':
            self.w = torch.nn.Parameter(torch.full((q, 1), logit))
        elif mode == 'channel':
            self.w = torch.nn.Parameter(torch.full((1, channels), logit))
        elif mode == 'additive':
            self.cb = torch.nn.Parameter(torch.full((channels,), logit))
            self.qo = torch.nn.Parameter(torch.zeros(q))
        elif mode == 'table':
            self.w = torch.nn.Parameter(torch.full((q, channels), logit))
        else:
            raise ValueError(mode)

    def forward(self):
        if self.mode == 'additive':
            off = self.qo - self.qo.mean()
            logits = self.cb[None, :] + off[:, None]
        else:
            logits = self.w
        return logits.sigmoid()


@torch.no_grad()
def fit_flexible_static(backbone, train, lookback, horizon, channels, default_alpha, batch_size, mode, q):
    eff_bs = max(batch_size, 256 if channels > 100 else 1024)
    if mode in ('global', 'quarter', 'channel', 'table'):
        num = torch.zeros(q, channels, dtype=torch.float64)
        den = torch.zeros(q, channels, dtype=torch.float64)
        for xy in train.split(eff_bs):
            t, f = branch_outputs(backbone, xy[:, :lookback].contiguous())
            d = (t - f).unflatten(1, (q, horizon // q)).double()
            r = (xy[:, lookback:] - f).unflatten(1, (q, horizon // q)).double()
            num += (d * r).sum(dim=(0, 2))
            den += d.square().sum(dim=(0, 2))
        axes = {'global': (0, 1), 'quarter': (1,), 'channel': (0,), 'table': ()}[mode]
        if axes:
            num = num.sum(dim=axes, keepdim=True)
            den = den.sum(dim=axes, keepdim=True)
        alpha = torch.where(den > 1e-12, (num / den.clamp_min(1e-12)).clamp(0.0, 1.0), default_alpha).float()
        return alpha.expand(q, channels)

    # additive L-BFGS
    sq_sum = torch.zeros(q, channels, dtype=torch.float64)
    cr_sum = torch.zeros(q, channels, dtype=torch.float64)
    for xy in train.split(eff_bs):
        t, f = branch_outputs(backbone, xy[:, :lookback].contiguous())
        d = (t - f).unflatten(1, (q, horizon // q)).double()
        r = (xy[:, lookback:] - f).unflatten(1, (q, horizon // q)).double()
        sq_sum += d.square().sum(dim=(0, 2))
        cr_sum += (d * r).sum(dim=(0, 2))
    count = len(train) * horizon * channels
    gate = FlexibleGate('additive', q, channels, default_alpha).double()
    opt = torch.optim.LBFGS(gate.parameters(), lr=1.0, max_iter=60, max_eval=90,
                            tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        a = gate()
        loss = ((sq_sum * a - 2.0 * cr_sum) * a).sum() / count
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    return gate().detach().float()


class StaticAlphaWrapper(torch.nn.Module):
    def __init__(self, backbone, alpha_qc: torch.Tensor):
        super().__init__()
        self.backbone = backbone
        q = alpha_qc.shape[0]
        self.register_buffer('alpha_hc', alpha_qc.repeat_interleave(backbone.pred_len // q, dim=0).unsqueeze(0))

    def forward(self, x):
        t, f = branch_outputs(self.backbone, x)
        return f + (t - f) * self.alpha_hc


@torch.no_grad()
def _collect_train_stats_hc(bb, train, lookback, horizon, channels, eff_bs):
    num_hc = torch.zeros(horizon, channels, dtype=torch.float64)
    den_hc = torch.zeros(horizon, channels, dtype=torch.float64)
    for xy in train.split(eff_bs):
        t, f = branch_outputs(bb, xy[:, :lookback].contiguous())
        d = (t - f).double()
        r = (xy[:, lookback:] - f).double()
        num_hc += (d * r).sum(dim=0)
        den_hc += d.square().sum(dim=0)
    return num_hc, den_hc


def _solve_additive_from_stats(num_hc: torch.Tensor, den_hc: torch.Tensor, q: int, channels: int,
                               default_alpha: float, n_train: int, horizon: int) -> torch.Tensor:
    step_len = horizon // q
    sq_sum = den_hc.unflatten(0, (q, step_len)).sum(dim=1)
    cr_sum = num_hc.unflatten(0, (q, step_len)).sum(dim=1)
    count = n_train * horizon * channels
    gate = FlexibleGate('additive', q, channels, default_alpha).double()
    opt = torch.optim.LBFGS(gate.parameters(), lr=1.0, max_iter=60, max_eval=90,
                            tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        a = gate()
        loss = ((sq_sum * a - 2.0 * cr_sum) * a).sum() / count
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    return gate().detach().float().repeat_interleave(step_len, dim=0)


def _solve_ramp_from_stats(num_hc: torch.Tensor, den_hc: torch.Tensor, default_alpha: float) -> torch.Tensor:
    H = num_hc.shape[0]
    u = torch.linspace(0.0, 1.0, H, dtype=torch.float64).unsqueeze(1)
    A = (den_hc * (1.0 - u) ** 2).sum(0)
    B_r = (den_hc * u * (1.0 - u)).sum(0)
    C_r = (den_hc * u ** 2).sum(0)
    P_r = (num_hc * (1.0 - u)).sum(0)
    Q_r = (num_hc * u).sum(0)
    end = torch.full_like(P_r, default_alpha)
    for _ in range(100):
        start = ((P_r - B_r * end) / A.clamp_min(1e-12)).clamp(0.0, 1.0)
        end = ((Q_r - B_r * start) / C_r.clamp_min(1e-12)).clamp(0.0, 1.0)
    return ((1.0 - u) * start + u * end).float()


@torch.no_grad()
def _eval_alphas_single_pass(bb, windows, lookback, eff_bs, alpha_map):
    H = windows.shape[1] - lookback
    C = windows.shape[-1]
    denom = float(len(windows) * H * C)
    sq_tot = {k: 0.0 for k in alpha_map}
    ab_tot = {k: 0.0 for k in alpha_map}
    for xy in windows.split(eff_bs):
        t, f = branch_outputs(bb, xy[:, :lookback].contiguous())
        d = t - f
        y = xy[:, lookback:]
        for name, a_hc in alpha_map.items():
            err = (f + d * a_hc.unsqueeze(0)) - y
            sq_tot[name] += float(err.square().sum(dtype=torch.float64).item())
            ab_tot[name] += float(err.abs().sum(dtype=torch.float64).item())
    return {name: (sq_tot[name] / denom, ab_tot[name] / denom) for name in alpha_map}


def run_gate_granularity_and_physics(out_dir: Path):
    out_path = out_dir / 'gate_granularity_physics.json'
    if out_path.is_file():
        print('[SKIP] gate_granularity_physics.json', flush=True)
        return read_json(out_path)

    partial_path = out_dir / 'gate_granularity_physics_partial.json'
    res = read_json(partial_path) if partial_path.is_file() else {'pareto': {}, 'physics_correlation': {}}
    specs = [
        ('Weather', 96, [2023, 2024, 2025]),
        ('ETTh1', 96, [2023, 2024, 2025]),
        ('ETTh2', 96, [2023, 2024, 2025]),
        ('Weather', 336, [2023]),
        ('ETTh1', 336, [2023]),
        ('ECL', 96, [2023]),
    ]
    for ds, H, seeds in specs:
        spec_key = f'{ds}_H{H}'
        if spec_key in res['pareto']:
            print(f'  [SKIP pareto] {spec_key}', flush=True)
            continue
        sp = DATASET_SPECS[ds]
        L, B = 336, sp['batch']
        q_cands = [q for q in (2, 4, 8, 12, 24, H) if H % q == 0]
        entries_per_seed = []
        (train, val, test), _, cols, _ = load_windows_ext(ds, L, H, 'comparison')
        C = len(cols)
        eff_bs = max(B, 256 if C > 100 else 1024)
        for seed in seeds:
            bb_root = ROOT / 'results' / ('extended_datasets' if ds == 'ECL' else 'multi_horizon_benchmark') / 'backbones'
            bb_dir = find_archived_backbone(ds, 'MixLinear', L, H, seed, bb_root)
            if bb_dir is None:
                continue
            cfg = read_json(bb_dir / 'summary.json')['config']
            bb = build_mixlinear(L, H, C, cfg['period'], cfg['alpha'], cfg['lpf']).eval()
            bb.load_state_dict(torch.load(bb_dir / 'best.pt', map_location='cpu', weights_only=True))

            num_hc, den_hc = _collect_train_stats_hc(bb, train, L, H, C, eff_bs)

            configs = [('fixed', 1, 0), ('global', 1, 1)]
            for q in q_cands:
                configs.append((f'quarter_Q{q}', q, q))
            configs.append(('channel', 1, C))
            for q in [q for q in (4, 8, 12) if H % q == 0]:
                configs.append((f'additive_Q{q}', q, C + q - 1))
            configs.append(('ramp', H, 2 * C))
            for q in q_cands:
                configs.append((f'table_Q{q}', q, q * C))

            alpha_map = {}
            for name, q, dof in configs:
                if name == 'fixed':
                    alpha_map[name] = torch.full((H, C), cfg['alpha'], dtype=torch.float32)
                elif name == 'ramp':
                    alpha_map[name] = _solve_ramp_from_stats(num_hc, den_hc, cfg['alpha'])
                elif name.startswith('additive_'):
                    alpha_map[name] = _solve_additive_from_stats(num_hc, den_hc, q, C, cfg['alpha'], len(train), H)
                else:
                    mode = name.split('_')[0]
                    step_len = H // q
                    n_q = num_hc.unflatten(0, (q, step_len)).sum(dim=1)
                    d_q = den_hc.unflatten(0, (q, step_len)).sum(dim=1)
                    axes = {'global': (0, 1), 'quarter': (1,), 'channel': (0,), 'table': ()}[mode]
                    if axes:
                        n_q = n_q.sum(dim=axes, keepdim=True)
                        d_q = d_q.sum(dim=axes, keepdim=True)
                    a_qc = torch.where(d_q > 1e-12, (n_q / d_q.clamp_min(1e-12)).clamp(0.0, 1.0), cfg['alpha']).float()
                    alpha_map[name] = a_qc.expand(q, C).repeat_interleave(step_len, dim=0)

            val_eval = _eval_alphas_single_pass(bb, val, L, eff_bs, alpha_map)
            test_eval = _eval_alphas_single_pass(bb, test, L, eff_bs, alpha_map)
            row = {
                name: {
                    'dof': dof,
                    'val_mse': val_eval[name][0],
                    'test_mse': test_eval[name][0],
                    'test_mae': test_eval[name][1],
                }
                for name, _, dof in configs
            }
            entries_per_seed.append(row)

        if not entries_per_seed:
            continue
        agg_ds = {}
        for k in entries_per_seed[0]:
            agg_ds[k] = {
                'dof': entries_per_seed[0][k]['dof'],
                'val_mse': float(np.mean([e[k]['val_mse'] for e in entries_per_seed])),
                'test_mse': float(np.mean([e[k]['test_mse'] for e in entries_per_seed])),
                'test_mae': float(np.mean([e[k]['test_mae'] for e in entries_per_seed])),
            }
        res['pareto'][spec_key] = agg_ds
        save_json(partial_path, res)
        print(f'  [pareto] {spec_key} done', flush=True)

    # Physics correlation on Weather (21 vars) & ECL (321 vars) for H=96, s2023
    for ds in ('Weather', 'ECL'):
        if ds in res['physics_correlation']:
            print(f'  [SKIP physics] {ds}', flush=True)
            continue
        sp = DATASET_SPECS[ds]
        L, H, B = 336, 96, sp['batch']
        (train, val, test), _, cols, _ = load_windows_ext(ds, L, H, 'comparison')
        C = len(cols)
        eff_bs = max(B, 256 if C > 100 else 1024)
        bb_root = ROOT / 'results' / ('extended_datasets' if ds == 'ECL' else 'multi_horizon_benchmark') / 'backbones'
        bb_dir = find_archived_backbone(ds, 'MixLinear', L, H, 2023, bb_root)
        cfg = read_json(bb_dir / 'summary.json')['config']
        bb = build_mixlinear(L, H, C, cfg['period'], cfg['alpha'], cfg['lpf']).eval()
        bb.load_state_dict(torch.load(bb_dir / 'best.pt', map_location='cpu', weights_only=True))

        # Stream training features to avoid huge RAM on ECL
        peak_sum = torch.zeros(C, dtype=torch.float64)
        drift_sum = torch.zeros(C, dtype=torch.float64)
        for xy in train.split(eff_bs):
            f_blk = history_features(xy[:, :L].contiguous(), (0, 1)).double()  # [b, C, 2]
            drift_sum += f_blk[..., 0].sum(0)
            peak_sum += f_blk[..., 1].sum(0)
        mean_drift = (drift_sum / len(train)).numpy()
        mean_peak = (peak_sum / len(train)).numpy()

        # Daily lag autocorrelation on standardized train series
        raw, _, _ = load_raw(ds)
        tr_end = split_borders(ds, 'comparison')[0]
        tr_series = raw[:tr_end]
        lag = sp['seasonal_period']
        acf_vals = []
        for c in range(C):
            s = tr_series[:, c]
            s = (s - s.mean()) / (s.std() + 1e-12)
            acf_vals.append(float(np.corrcoef(s[:-lag], s[lag:])[0, 1]))
        acf_arr = np.nan_to_num(np.array(acf_vals), nan=0.0)

        tbl = fit_table_closed_form(bb, train, L, H, C, cfg['alpha'], eff_bs)
        alpha_bar_frozen = tbl.mean(dim=0).numpy()

        # Also check joint table alpha if present
        cell_p = ROOT / 'results' / ('extended_datasets' if ds == 'ECL' else 'multi_horizon_benchmark') / 'cells' / f'{ds}_H96_s2023' / 'summary.json'
        alpha_bar_joint = None
        if cell_p.is_file():
            cs = read_json(cell_p)
            jt_tbl = np.array(cs['methods']['MixLinear_JointTable']['joint_table_alpha'])
            alpha_bar_joint = jt_tbl.mean(axis=0)

        def corr_dict(x_vec, y_vec):
            pr, pp = pearsonr(x_vec, y_vec)
            sr, sp_ = spearmanr(x_vec, y_vec)
            return {'pearson_r': float(pr), 'pearson_p': float(pp), 'spearman_rho': float(sr), 'spearman_p': float(sp_)}

        res['physics_correlation'][ds] = {
            'columns': cols,
            'mean_peak_energy_ratio': mean_peak.tolist(),
            'mean_drift_ratio': mean_drift.tolist(),
            'daily_acf': acf_arr.tolist(),
            'frozen_alpha_bar': alpha_bar_frozen.tolist(),
            'joint_alpha_bar': alpha_bar_joint.tolist() if alpha_bar_joint is not None else None,
            'corr_frozen_vs_peak': corr_dict(mean_peak, alpha_bar_frozen),
            'corr_frozen_vs_acf': corr_dict(acf_arr, alpha_bar_frozen),
            'corr_frozen_vs_drift': corr_dict(mean_drift, alpha_bar_frozen),
            'corr_joint_vs_peak': corr_dict(mean_peak, alpha_bar_joint) if alpha_bar_joint is not None else None,
            'corr_joint_vs_acf': corr_dict(acf_arr, alpha_bar_joint) if alpha_bar_joint is not None else None,
        }
        save_json(partial_path, res)
        print(f'  [physics] {ds} done', flush=True)

    save_json(out_path, res)
    if partial_path.is_file():
        partial_path.unlink()
    print('[Saved] gate_granularity_physics.json', flush=True)
    return res


def train_and_eval_mix_and_gate(ds, L, H, split, seed, alpha, period, lpf, lr, batch, patience=10, max_epochs=30, train_stride=1):
    (train, val, test), borders, cols, digest = load_windows_ext(ds, L, H, split)
    train_fit = train[::train_stride]
    C = len(cols)
    torch.manual_seed(seed)
    np.random.seed(seed)
    bb = build_mixlinear(L, H, C, period, alpha, lpf)
    opt = torch.optim.Adam(bb.parameters(), lr=lr)
    torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=max_epochs, steps_per_epoch=max(1, len(train_fit) // batch), pct_start=0.3)
    ntrain = (len(train_fit) // batch) * batch
    best_val, best_ep, best_st = float('inf'), 0, None
    for ep in range(1, max_epochs + 1):
        bb.train()
        rng = torch.Generator().manual_seed(seed + 100003 * ep)
        for ids in torch.randperm(len(train_fit), generator=rng)[:ntrain].split(batch):
            xy = train_fit[ids]
            loss = (bb(xy[:, :L].contiguous()) - xy[:, L:]).square().mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        vm = evaluate_model(bb, val, L, batch, collect_channel=False)
        if vm['mse'] <= best_val:
            best_val, best_ep = vm['mse'], ep
            best_st = {k: v.detach().clone() for k, v in bb.state_dict().items()}
        if ep - best_ep >= patience:
            break
        opt.param_groups[0]['lr'] = lr * (0.8 ** max(0, ep - 3))
    bb.load_state_dict(best_st)
    fixed_test = evaluate_model(bb, test, L, batch, collect_channel=False)

    tbl = fit_table_closed_form(bb, train_fit, L, H, C, alpha, batch)
    gate = FusionGate('table', C, alpha)
    with torch.no_grad():
        gate.logits.copy_(torch.logit(tbl, eps=0.005))
    jm = GatedPredictor(bb, gate, freeze_backbone=False)
    ti = train_equal_budget(
        jm, train_fit, val, L, batch, seed,
        [{'params': jm.backbone.parameters(), 'lr': 0.001}, {'params': jm.gate.parameters(), 'lr': 0.01}],
    )
    joint_test = evaluate_model(jm, test, L, batch, collect_channel=False)
    return {
        'fixed': {'val_mse': float(best_val), 'test_mse': fixed_test['mse'], 'test_mae': fixed_test['mae'], 'best_epoch': best_ep},
        'joint_table': {'val_mse': ti['best_val_mse'], 'test_mse': joint_test['mse'], 'test_mae': joint_test['mae'], 'best_epoch': ti['best_epoch']},
    }


def run_protocol_and_lookback(out_dir: Path, parts=('cross', 'lookback_ett', 'lookback_weather', 'official_weather')):
    out_path = out_dir / 'protocol_lookback.json'
    res = read_json(out_path) if out_path.is_file() else {'protocol_cross': {}, 'lookback_sweep': {}, 'official_weather_L720': {}}

    def flush_res():
        save_json(out_path, res)

    # 1. 2x2 Protocol cross on ETTh1 & ETTh2 (H=96, 3 seeds)
    if 'cross' in parts:
        for ds in ('ETTh1', 'ETTh2'):
            sp = DATASET_SPECS[ds]
            res['protocol_cross'].setdefault(ds, {})
            for split in ('official', 'comparison'):
                for L in (336, 720):
                    key = f'{split}_L{L}'
                    if key in res['protocol_cross'][ds]:
                        continue
                    dl_mses, dl_maes = [], []
                    fx_mses, fx_maes = [], []
                    jt_mses, jt_maes = [], []
                    for seed in (2023, 2024, 2025):
                        (train, val, test), _, cols, _ = load_windows_ext(ds, L, 96, split)
                        C = len(cols)
                        dl = build_baseline('DLinear', L, 96, C)
                        dl_res = train_baseline('DLinear', dl, train, val, test, L, sp['batch'], seed)
                        dl_mses.append(dl_res['test']['mse']); dl_maes.append(dl_res['test']['mae'])

                        mr = train_and_eval_mix_and_gate(ds, L, 96, split, seed, 0.25, sp['period'], sp['lpf'], sp['lr'], sp['batch'])
                        fx_mses.append(mr['fixed']['test_mse']); fx_maes.append(mr['fixed']['test_mae'])
                        jt_mses.append(mr['joint_table']['test_mse']); jt_maes.append(mr['joint_table']['test_mae'])
                    res['protocol_cross'][ds][key] = {
                        'DLinear': {'mse_mean': float(np.mean(dl_mses)), 'mse_std': float(np.std(dl_mses, ddof=1)), 'mae_mean': float(np.mean(dl_maes))},
                        'MixLinear_Fixed': {'mse_mean': float(np.mean(fx_mses)), 'mse_std': float(np.std(fx_mses, ddof=1)), 'mae_mean': float(np.mean(fx_maes))},
                        'MixLinear_JointTable': {'mse_mean': float(np.mean(jt_mses)), 'mse_std': float(np.std(jt_mses, ddof=1)), 'mae_mean': float(np.mean(jt_maes))},
                    }
                    flush_res()
                    print(f'  [protocol_cross] {ds} {key} done', flush=True)

    # 2. Lookback sensitivity: L in {96, 192, 336, 504, 720}
    lookback_ds = []
    if 'lookback_ett' in parts:
        lookback_ds.extend(['ETTh1', 'ETTh2'])
    if 'lookback_weather' in parts:
        lookback_ds.append('Weather')
    for ds in lookback_ds:
        sp = DATASET_SPECS[ds]
        w_stride = 5 if ds == 'Weather' else 1
        w_b = 256 if ds == 'Weather' else sp['batch']
        w_ep = 10 if ds == 'Weather' else 30
        w_pat = 4 if ds == 'Weather' else sp['patience']
        res['lookback_sweep'].setdefault(ds, {})
        for H in (96, 336):
            res['lookback_sweep'][ds].setdefault(f'H{H}', {})
            for L in (96, 192, 336, 504, 720):
                if str(L) in res['lookback_sweep'][ds][f'H{H}']:
                    continue
                (train, val, test), _, cols, _ = load_windows_ext(ds, L, H, 'comparison')
                C = len(cols)
                dl = build_baseline('DLinear', L, H, C)
                dl_res = train_baseline('DLinear', dl, train[::w_stride], val, test, L, w_b, 2023)
                mr = train_and_eval_mix_and_gate(ds, L, H, 'comparison', 2023, sp['alpha'], sp['period'], sp['lpf'], sp['lr'], w_b, patience=w_pat, max_epochs=w_ep, train_stride=w_stride)
                res['lookback_sweep'][ds][f'H{H}'][str(L)] = {
                    'DLinear': {'mse': dl_res['test']['mse'], 'mae': dl_res['test']['mae']},
                    'MixLinear_Fixed': {'mse': mr['fixed']['test_mse'], 'mae': mr['fixed']['test_mae']},
                    'MixLinear_JointTable': {'mse': mr['joint_table']['test_mse'], 'mae': mr['joint_table']['test_mae']},
                }
                flush_res()
                print(f'  [lookback] {ds} H={H} L={L} done', flush=True)

    # 3. Official Weather L=720 baseline (H in {96, 192, 336, 720}, s2023)
    if 'official_weather' in parts:
        for H in (96, 192, 336, 720):
            if str(H) in res['official_weather_L720']:
                continue
            alpha, lpf, _ = OFFICIAL_PRESETS['Weather'][H]
            (train, val, test), _, cols, _ = load_windows_ext('Weather', 720, H, 'official')
            dl = build_baseline('DLinear', 720, H, len(cols))
            dl_res = train_baseline('DLinear', dl, train[::5], val, test, 720, 256, 2023)
            mr = train_and_eval_mix_and_gate('Weather', 720, H, 'official', 2023, alpha, 12, lpf, 0.02, 256, patience=3, max_epochs=8, train_stride=5)
            res['official_weather_L720'][str(H)] = {
                'DLinear': {'mse': dl_res['test']['mse'], 'mae': dl_res['test']['mae']},
                'MixLinear_Fixed': mr['fixed'],
                'MixLinear_JointTable': mr['joint_table'],
            }
            flush_res()
            print(f'  [official_weather_L720] H={H} done', flush=True)

    flush_res()
    print('[Saved] protocol_lookback.json', flush=True)
    return res


def causal_impute_weather(raw: np.ndarray, train_border: int):
    """Strictly causal forward-fill imputation for -9999 sentinels (no future information)."""
    cleaned = raw.copy()
    is_anom = cleaned <= -9000.0
    train_medians = np.zeros(cleaned.shape[1], dtype=np.float64)
    for c in range(cleaned.shape[1]):
        valid_tr = cleaned[:train_border, c][~is_anom[:train_border, c]]
        train_medians[c] = float(np.median(valid_tr)) if len(valid_tr) > 0 else 0.0
        last_val = train_medians[c]
        for t in range(len(cleaned)):
            if is_anom[t, c]:
                cleaned[t, c] = last_val
            else:
                last_val = cleaned[t, c]
    return cleaned, is_anom


@torch.no_grad()
def eval_masked(model, windows, lookback, batch_size, clean_mask_bool):
    model.eval()
    C = windows.shape[-1]
    sq_all = torch.zeros(C, dtype=torch.float64)
    ab_all = torch.zeros(C, dtype=torch.float64)
    sq_cln = torch.zeros(C, dtype=torch.float64)
    ab_cln = torch.zeros(C, dtype=torch.float64)
    n_cln = 0
    eff_bs = max(batch_size, 256 if C > 100 else 1024)
    for idx in range(0, len(windows), eff_bs):
        xy = windows[idx:idx + eff_bs]
        m_sub = clean_mask_bool[idx:idx + eff_bs]
        err = model(xy[:, :lookback].contiguous()) - xy[:, lookback:]
        sq = err.square()
        ab = err.abs()
        sq_all += sq.sum((0, 1), dtype=torch.float64)
        ab_all += ab.sum((0, 1), dtype=torch.float64)
        if m_sub.any():
            sq_cln += sq[m_sub].sum((0, 1), dtype=torch.float64)
            ab_cln += ab[m_sub].sum((0, 1), dtype=torch.float64)
            n_cln += int(m_sub.sum())
    h = windows.shape[1] - lookback
    d_all = len(windows) * h
    d_cln = max(1, n_cln * h)
    return {
        'all_mse': float(sq_all.mean().item() / d_all),
        'all_mae': float(ab_all.mean().item() / d_all),
        'all_channel_mse': (sq_all / d_all).tolist(),
        'clean_mask_windows': int(n_cln),
        'clean_mse': float(sq_cln.mean().item() / d_cln),
        'clean_mae': float(ab_cln.mean().item() / d_cln),
        'clean_channel_mse': (sq_cln / d_cln).tolist(),
    }


def run_weather_anomaly_hygiene(out_dir: Path, max_runs: int = 6):
    out_path = out_dir / 'weather_anomaly_hygiene.json'
    if out_path.is_file():
        print('[SKIP] weather_anomaly_hygiene.json', flush=True)
        return read_json(out_path)

    partial_path = out_dir / 'weather_anomaly_hygiene_partial.json'
    partial = read_json(partial_path) if partial_path.is_file() else {}

    raw, cols, _ = load_raw('Weather')
    tr_b, val_b, end_b = split_borders('Weather', 'comparison')
    cleaned, is_anom = causal_impute_weather(raw, tr_b)
    anom_counts = {}
    for c_idx, name in enumerate(cols):
        tot = int(is_anom[:, c_idx].sum())
        if tot > 0:
            anom_counts[name] = {
                'total': tot,
                'train': int(is_anom[:tr_b, c_idx].sum()),
                'val': int(is_anom[tr_b:val_b, c_idx].sum()),
                'test': int(is_anom[val_b:end_b, c_idx].sum()),
            }

    L, H, B = 336, 96, 256
    sp = DATASET_SPECS['Weather']
    anom_tensor = torch.from_numpy(is_anom.any(axis=1))
    anom_win = anom_tensor.unfold(0, L + H, 1)
    test_anom_target = anom_win[val_b - L:end_b - L - H + 1, L:].any(dim=1).numpy()
    clean_mask = ~test_anom_target

    results = {'anomaly_counts': anom_counts, 'test_windows_total': int(len(clean_mask)),
               'test_windows_clean_target': int(clean_mask.sum()), 'versions': {}}

    runs_done = 0
    for ver_name, arr in [('raw_with_minus9999', raw), ('causal_imputed', cleaned)]:
        partial.setdefault(ver_name, {})
        (train, val, test), _, _, _ = load_windows_ext('Weather', L, H, 'comparison', raw_override=arr)
        train_fit = train[::2]
        C = len(cols)
        dl_list, fx_list, jt_list = [], [], []
        for seed in (2023, 2024, 2025):
            skey = str(seed)
            if skey in partial[ver_name]:
                ev = partial[ver_name][skey]
                dl_list.append(ev['DLinear']); fx_list.append(ev['MixLinear_Fixed']); jt_list.append(ev['MixLinear_JointTable'])
                continue
            if runs_done >= max_runs:
                print(f'[HYGIENE_PARTIAL] completed {runs_done}/{max_runs} new runs; resume later', flush=True)
                return None
            dl = build_baseline('DLinear', L, H, C)
            _ = train_baseline('DLinear', dl, train_fit, val, test, L, B, seed, epochs=10, patience=3)
            dl_ev = eval_masked(dl, test, L, B, clean_mask)

            torch.manual_seed(seed); np.random.seed(seed)
            bb = build_mixlinear(L, H, C, sp['period'], sp['alpha'], sp['lpf'])
            opt = torch.optim.Adam(bb.parameters(), lr=sp['lr'])
            torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=sp['lr'], epochs=10, steps_per_epoch=max(1, len(train_fit) // B), pct_start=0.3)
            ntrain = (len(train_fit) // B) * B
            best_v, best_e, best_s = float('inf'), 0, None
            for ep in range(1, 11):
                bb.train()
                rng = torch.Generator().manual_seed(seed + 100003 * ep)
                for ids in torch.randperm(len(train_fit), generator=rng)[:ntrain].split(B):
                    xy = train_fit[ids]
                    loss = (bb(xy[:, :L].contiguous()) - xy[:, L:]).square().mean()
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                vm = evaluate_model(bb, val, L, B, collect_channel=False)
                if vm['mse'] <= best_v:
                    best_v, best_e = vm['mse'], ep
                    best_s = {k: v.detach().clone() for k, v in bb.state_dict().items()}
                if ep - best_e >= 3:
                    break
                opt.param_groups[0]['lr'] = sp['lr'] * (0.8 ** max(0, ep - 3))
            bb.load_state_dict(best_s)
            fx_ev = eval_masked(bb, test, L, B, clean_mask)

            tbl = fit_table_closed_form(bb, train_fit, L, H, C, sp['alpha'], B)
            gate = FusionGate('table', C, sp['alpha'])
            with torch.no_grad():
                gate.logits.copy_(torch.logit(tbl, eps=0.005))
            jm = GatedPredictor(bb, gate, freeze_backbone=False)
            train_equal_budget(jm, train_fit, val, L, B, seed,
                               [{'params': jm.backbone.parameters(), 'lr': 0.001}, {'params': jm.gate.parameters(), 'lr': 0.01}])
            jt_ev = eval_masked(jm, test, L, B, clean_mask)
            partial[ver_name][skey] = {'DLinear': dl_ev, 'MixLinear_Fixed': fx_ev, 'MixLinear_JointTable': jt_ev}
            save_json(partial_path, partial)
            runs_done += 1
            print(f'  [hygiene] {ver_name} s={seed} done', flush=True)
            dl_list.append(dl_ev); fx_list.append(fx_ev); jt_list.append(jt_ev)

        def agg_evals(ev_list):
            ch_all = np.mean([e['all_channel_mse'] for e in ev_list], axis=0)
            ch_cln = np.mean([e['clean_channel_mse'] for e in ev_list], axis=0)
            anom_ch = {name: {'all_mse': float(ch_all[cols.index(name)]), 'clean_mse': float(ch_cln[cols.index(name)])}
                       for name in anom_counts}
            return {
                'all_mse_mean': float(np.mean([e['all_mse'] for e in ev_list])),
                'all_mae_mean': float(np.mean([e['all_mae'] for e in ev_list])),
                'clean_mse_mean': float(np.mean([e['clean_mse'] for e in ev_list])),
                'clean_mae_mean': float(np.mean([e['clean_mae'] for e in ev_list])),
                'affected_channels': anom_ch,
            }

        results['versions'][ver_name] = {
            'DLinear': agg_evals(dl_list),
            'MixLinear_Fixed': agg_evals(fx_list),
            'MixLinear_JointTable': agg_evals(jt_list),
        }

    save_json(out_path, results)
    if partial_path.is_file():
        partial_path.unlink()
    print('[Saved] weather_anomaly_hygiene.json', flush=True)
    return results


def run_period_lpf_grid(out_dir: Path, datasets=('ETTh1', 'ETTh2', 'Weather'), periods=(4, 8, 12, 24)):
    out_path = out_dir / 'period_lpf_grid.json'
    res = read_json(out_path) if out_path.is_file() else {}

    for ds in datasets:
        sp = DATASET_SPECS[ds]
        w_stride = 5 if ds == 'Weather' else 1
        w_b = 256 if ds == 'Weather' else sp['batch']
        w_ep = 10 if ds == 'Weather' else 30
        w_pat = 4 if ds == 'Weather' else sp['patience']
        L, H = 336, 96
        res.setdefault(ds, {})
        for p in periods:
            res[ds].setdefault(str(p), {})
            for lpf in (1, 2, 4, 7):
                if str(lpf) in res[ds][str(p)]:
                    continue
                mr = train_and_eval_mix_and_gate(ds, L, H, 'comparison', 2023, sp['alpha'], p, lpf, sp['lr'], w_b, patience=w_pat, max_epochs=w_ep, train_stride=w_stride)
                res[ds][str(p)][str(lpf)] = {
                    'fixed_mse': mr['fixed']['test_mse'],
                    'joint_mse': mr['joint_table']['test_mse'],
                    'fixed_val': mr['fixed']['val_mse'],
                    'joint_val': mr['joint_table']['val_mse'],
                }
                save_json(out_path, res)
                print(f'  [grid] {ds} P={p} lpf={lpf} done', flush=True)
    save_json(out_path, res)
    print('[Saved] period_lpf_grid.json', flush=True)
    return res


def run_cpu_benchmark(out_dir: Path):
    out_path = out_dir / 'cpu_benchmark.json'
    if out_path.is_file():
        print('[SKIP] cpu_benchmark.json', flush=True)
        return read_json(out_path)

    torch.set_num_threads(1)
    L, H = 336, 96
    res = {}
    for ds in ('ETTh1', 'Weather'):
        sp = DATASET_SPECS[ds]
        C = sp['channels']
        (_, _, test), _, _, _ = load_windows_ext(ds, L, H, 'comparison')
        x = test[:32, :L].contiguous()

        bb = build_mixlinear(L, H, C, sp['period'], sp['alpha'], sp['lpf']).eval()
        models = {
            'RepeatLast': build_baseline('RepeatLast', L, H, C, sp['seasonal_period']),
            'SeasonalNaive': build_baseline('SeasonalNaive', L, H, C, sp['seasonal_period']),
            'NLinear': build_baseline('NLinear', L, H, C),
            'RLinear': build_baseline('RLinear', L, H, C),
            'DLinear': build_baseline('DLinear', L, H, C),
            'FITSLinear': build_baseline('FITSLinear', L, H, C),
            'MixLinear_Fixed': bb,
            'MixLinear_FrozenCompact': GatedPredictor(bb, FusionGate('additive', C, sp['alpha'])).eval(),
            'MixLinear_FrozenTable': GatedPredictor(bb, FusionGate('table', C, sp['alpha'])).eval(),
            'MixLinear_Ramp': RampPredictor(bb, torch.full((H, C), sp['alpha'])).eval(),
            'RouteMixLinear_Top4': SoftRoutedMixLinear(bb, FusionGate('table', C, sp['alpha']), 'peak', 4, freeze_backbone=True, hard_routing=True).eval(),
        }
        ds_bench = {}
        with torch.inference_mode():
            for name, m in models.items():
                stats = param_stats(m)
                timings = {}
                for bsz in (1, 32):
                    bx = x[:bsz]
                    for _ in range(30):
                        m(bx)
                    times = []
                    for _ in range(300):
                        t0 = time.perf_counter_ns()
                        m(bx)
                        times.append((time.perf_counter_ns() - t0) / 1000.0)
                    timings[f'batch_{bsz}'] = {
                        'p50_us': float(statistics.median(times)),
                        'p95_us': float(np.quantile(times, 0.95)),
                    }
                ds_bench[name] = {**stats, **timings}
        res[ds] = ds_bench
    save_json(out_path, res)
    print('[Saved] cpu_benchmark.json', flush=True)
    return res


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tasks', nargs='+', default=['pareto', 'protocol', 'hygiene', 'grid', 'bench'])
    p.add_argument('--protocol-parts', nargs='+', default=['cross', 'lookback_ett', 'lookback_weather', 'official_weather'])
    p.add_argument('--grid-datasets', nargs='+', default=['ETTh1', 'ETTh2', 'Weather'])
    p.add_argument('--grid-periods', nargs='+', type=int, default=[4, 8, 12, 24])
    p.add_argument('--max-runs', type=int, default=6)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--out', type=Path, default=ROOT / 'results' / 'diagnostics_extended')
    args = p.parse_args()
    warnings.filterwarnings('ignore', message='Complex modules are a new feature')
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    if 'pareto' in args.tasks:
        run_gate_granularity_and_physics(args.out)
    if 'protocol' in args.tasks:
        run_protocol_and_lookback(args.out, parts=tuple(args.protocol_parts))
    if 'hygiene' in args.tasks:
        run_weather_anomaly_hygiene(args.out, max_runs=args.max_runs)
    if 'grid' in args.tasks:
        run_period_lpf_grid(args.out, datasets=tuple(args.grid_datasets), periods=tuple(args.grid_periods))
    if 'bench' in args.tasks:
        run_cpu_benchmark(args.out)
