"""Fit fusion on frozen MixLinear branches using only training targets, then select on validation."""
import argparse
import contextlib
import json
import os
import warnings
from pathlib import Path

import numpy as np
import torch

from run import build_model, load_windows


# Axes are [history regime, horizon quarter, channel]. Shared axes are reduced at fit time.
SHARED_AXES = {'global': (0, 1, 2), 'quarter': (0, 2), 'channel': (0, 1),
               'quarter_channel': (0,), 'shift_channel': (1,)}


def components(model, x):
    original = model.alpha
    try:
        model.alpha = 0.
        freq = model(x)
        model.alpha = 1.
        time = model(x)
    finally:
        model.alpha = original
    # Both endpoint predictions already include the same historical mean.
    return freq, time - freq


def history_regime(x):
    half = x.size(1) // 2
    drift = (x[:, half:].mean(1) - x[:, :half].mean(1)).abs()
    return (drift > x.std(1, unbiased=False).clamp_min(1.e-6)).long()


def fit(model, windows, L, H, B, C):
    denominator = torch.zeros(2, 4, C, dtype=torch.float64)
    numerator = torch.zeros_like(denominator)
    for xy in windows.split(B):
        x, y = xy[:, :L].contiguous(), xy[:, L:]
        f, difference = components(model, x)
        regime = history_regime(x)
        for quarter in range(4):
            step = slice(quarter * H // 4, (quarter + 1) * H // 4)
            d = difference[:, step].double()
            target = (y[:, step] - f[:, step]).double()
            n, t = (d * target).sum(1), d.square().sum(1)
            for group in (0, 1):
                mask = regime == group
                numerator[group, quarter] += (n * mask).sum(0)
                denominator[group, quarter] += (t * mask).sum(0)
    shape = (2, 4, C)
    weights = {'fixed': torch.full(shape, model.alpha)}
    for name, axes in SHARED_AXES.items():
        n = numerator.sum(axes, keepdim=True)
        t = denominator.sum(axes, keepdim=True)
        alpha = torch.where(t > 1e-12, n / t.clamp_min(1e-12), model.alpha).clamp(0., 1.)
        weights[name] = alpha.expand(shape).float()
    return weights


def score(model, windows, L, H, B, C, tables, other_model=None):
    squared, absolute, traces = {}, {}, {}
    keys = list(tables) + (['DLinear'] if other_model is not None else [])
    for key in keys:
        squared[key] = torch.zeros(C, dtype=torch.float64)
        absolute[key] = torch.zeros_like(squared[key]); traces[key] = []
    channel = torch.arange(C)[None, None, :]
    quarter = torch.repeat_interleave(torch.arange(4), torch.tensor([(q+1)*H//4-q*H//4 for q in range(4)]))[None, :, None]
    for xy in windows.split(B):
        x, y = xy[:, :L].contiguous(), xy[:, L:]
        f, difference = components(model, x)
        group = history_regime(x)[:, None, :]
        for key in keys:
            pred = other_model(x) if key == 'DLinear' else f + tables[key][group, quarter, channel] * difference
            error = pred - y
            sq = error.square()
            squared[key] += sq.sum((0, 1), dtype=torch.float64)
            absolute[key] += error.abs().sum((0, 1), dtype=torch.float64)
            traces[key].append(sq.mean((1, 2), dtype=torch.float64).numpy())
    count = len(windows) * H
    return ({key: {'mse': squared[key].mean().item()/count, 'mae': absolute[key].mean().item()/count,
                   'channel_mse': (squared[key]/count).tolist()} for key in keys},
            {key: np.concatenate(vals) for key, vals in traces.items()})


def bootstrap_delta(delta, width, n=2000):
    # Circular moving blocks of adjacent forecast origins preserve local dependence.
    rng = np.random.default_rng(5107)
    blocks = (len(delta) + width - 1) // width
    starts = rng.integers(0, len(delta), (n, blocks))
    wrapped = np.r_[delta, delta[:width]]
    sums = np.r_[0., np.cumsum(wrapped)]
    sizes = np.full(blocks, width); sizes[-1] = len(delta) - width*(blocks-1)
    samples = (sums[starts + sizes] - sums[starts]).sum(1) / len(delta)
    return [float(x) for x in np.quantile(samples, [.025, .975])]


def param_count(table, C):
    return {'fixed': 0, 'global': 1, 'quarter': 4, 'channel': C, 'quarter_channel': 4*C, 'shift_channel': 2*C}[table]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mix_dir', type=Path); p.add_argument('dlinear_dir', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--family', choices=('auto', 'fixed', *SHARED_AXES), default='auto',
                   help='Fix a gate family for a confirmation run, or select by validation MSE')
    paths = p.parse_args()
    reports = [json.loads((path/'summary.json').read_text()) for path in (paths.mix_dir, paths.dlinear_dir)]
    a, da = [r['config'] for r in reports]
    for k in ('protocol','dataset','lookback','horizon','seed'):
        assert a[k] == da[k], k
    assert a['model'] == 'MixLinear' and da['model'] == 'DLinear'
    assert reports[0]['borders'] == reports[1]['borders']
    torch.set_num_threads(2)
    L, H, B = a['lookback'], a['horizon'], a['batch']
    (train, val, test), borders, columns = load_windows(a['dataset'], L, H, a.get('ett_boundaries') or a['protocol'])
    C = len(columns)
    models = [build_model(cfg, C).eval() for cfg in [a, da]]
    for model, path in zip(models, (paths.mix_dir, paths.dlinear_dir)):
        model.load_state_dict(torch.load(path/'best.pt', weights_only=True))
    mix, dlinear = models
    with torch.no_grad(), open(os.devnull,'w') as log, contextlib.redirect_stdout(log):
        probe = train[torch.linspace(0, len(train)-1, 32).long(), :L].contiguous()
        mu = probe.mean(1, keepdim=True); scale = (probe.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        original = mix(probe)
        revin_error = (mix((probe-mu)/scale)*scale + mu - original).abs().max().item()
        f,d = components(mix,probe)
        fusion_error = (f + mix.alpha*d - original).abs().max().item()
        assert revin_error < 1e-4 and fusion_error < 1e-4
        tables = fit(mix, train, L, H, B, C)
        validation, _ = score(mix, val, L, H, B, C, tables)
        selected = (min(validation, key=lambda key: validation[key]['mse'])
                    if paths.family == 'auto' else paths.family)
        selected_tables = {key:tables[key] for key in ('fixed', selected)}
        test_metrics, traces = score(mix, test, L, H, B, C, selected_tables, dlinear)
        for key, reference in zip(('fixed','DLinear'), reports):
            assert abs(test_metrics[key]['mse']-reference['test']['mse']) < 1e-6
    cis = {}
    for other in [selected, 'DLinear']:
        delta = traces[other] - traces['fixed']
        cis[other] = {str(width):bootstrap_delta(delta, width) for width in [H, 7*(24 if a['dataset'].startswith('ETTh') else 144)]}
    out = {'mix_run':paths.mix_dir.name, 'dlinear_run':paths.dlinear_dir.name, 'borders':borders,
           'mix_checkpoint':os.path.relpath((paths.mix_dir/'best.pt').resolve(), paths.out.parent.resolve()),
           'columns':columns, 'max_abs_noaffine_revin_probe':revin_error, 'max_abs_decomposition_probe':fusion_error,
           'extra_coefficients':{k:param_count(k,C) for k in tables}, 'val_mse':{k:v['mse'] for k,v in validation.items()},
           'selected':selected, 'family_selection':paths.family, 'test':test_metrics, 'paired_test_mse_ci95_vs_fixed':cis,
           'selected_alpha':tables[selected].tolist(), 'origins':list(map(len,(train,val,test)))}
    paths.out.parent.mkdir(parents=True, exist_ok=True)
    paths.out.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(a['dataset'], selected, [(k,round(v['mse'],6),round(v['mae'],6)) for k,v in test_metrics.items()], 'max RevIN diff',revin_error)


if __name__ == '__main__':
    warnings.filterwarnings('ignore', message='Complex modules are a new feature')
    warnings.filterwarnings('ignore', message='Casting complex values to real')
    main()
