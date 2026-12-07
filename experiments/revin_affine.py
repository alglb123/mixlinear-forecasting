"""Fit the identifiable RevIN affine parameters on a frozen static MixLinear gate."""
import argparse
import contextlib
import hashlib
import io
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from compact_gate import QUARTERS, FusionGate, GatedPredictor, branch_core
from diagnose import bootstrap_delta
from run import FILES, HASHES, ROOT, build_model, load_windows
from run_compact_gates import read_json, save_json

EPS = 1e-5
MIN_MEAN_SQUARE = 1e-12
GRID = (0., .25, .5, 1.)  # ascending order breaks validation ties in favour of less change


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def static_core(model, x):
    if model.gate.family not in ('additive', 'table'):
        raise ValueError('The affine reduction is restricted to a static gate')
    t, f = branch_core(model.backbone, x)
    a = model.gate().repeat_interleave(t.shape[1] // QUARTERS, dim=1)
    return f + (t - f) * a


def unit_response(model):
    p = model.backbone
    ones = next(p.conv1d.parameters()).new_ones(1, p.seq_len, p.enc_in)
    return static_core(model, ones) - 1


def scale(x):
    return (x.var(dim=1, correction=0, keepdim=True) + EPS).sqrt()


def predict_affine(model, history, ratio, response=None):
    """Inference uses history only; ratio is the already-shrunk per-channel beta/gamma."""
    if response is None:
        response = unit_response(model)
    return model(history) + (scale(history) * response) * ratio


class SelectedAffine(torch.nn.Module):
    """Locked inference model; inputs must use the archived train-only standardization."""
    def __init__(self, model, ratio):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.register_buffer('ratio', ratio)
        self.register_buffer('response', unit_response(self.model).detach())
        self.active = bool(ratio.any())

    def forward(self, history):
        if not self.active:
            return self.model(history)
        return predict_affine(self.model, history, self.ratio, self.response)


def load_selected(selection_path):
    """Restore a selected predictor from local artifacts without loading any windows/labels."""
    selection = read_json(Path(selection_path))
    cfg_path = ROOT/'results'/selection['backbone']/'config.json'
    gate_path = ROOT/selection['gate_checkpoint']
    if sha(cfg_path) != selection['config_sha256'] or sha(gate_path) != selection['gate_sha256']:
        raise ValueError('The archived config or gate no longer matches this selection')
    meta = read_json(cfg_path)
    cfg, c = meta['config'], len(meta['columns'])
    ratio = torch.tensor(selection['beta_over_gamma_selected'], dtype=torch.float32)
    if ratio.shape != (c,) or not torch.isfinite(ratio).all():
        raise ValueError('Invalid fitted affine coefficient vector')
    model = GatedPredictor(build_model(cfg, c), FusionGate(selection['gate_family'], c, cfg['alpha']))
    model.load_state_dict(torch.load(gate_path, map_location='cpu', weights_only=True))
    return SelectedAffine(model, ratio).eval()


def check_identity(model, x, response):
    """Independent explicit normalize -> uncentered core -> inverse, including epsilon²."""
    c = x.shape[-1]
    gamma = torch.linspace(.65, 1.45, c)
    beta = torch.linspace(-.38, .27, c)
    errors = {}
    for name, hist, g, b in [('identity', x, torch.ones(c), torch.zeros(c)),
                              ('scale_only', x, gamma, torch.zeros(c)),
                              ('affine', x, gamma, beta),
                              ('constant', x[:, :1].expand_as(x).contiguous(), gamma, beta)]:
        m, s = hist.mean(1, keepdim=True), scale(hist)
        norm = (hist - m) / s * g + b
        explicit = (static_core(model, norm) - b) / (g + EPS**2) * s + m
        reduced = predict_affine(model, hist, b/g, response)
        torch.testing.assert_close(reduced, explicit, atol=6e-5, rtol=3e-5)
        errors[name] = (reduced-explicit).abs().max().item()
    return errors


def moments(model, windows, response, batch_size):
    """Float64 normal equations, one column per channel; never materialize all windows."""
    length = model.backbone.seq_len
    gram = torch.zeros(windows.shape[-1], dtype=torch.float64)
    cross = torch.zeros_like(gram)
    rss = torch.zeros_like(gram)
    for xy in windows.split(batch_size):
        x = xy[:, :length].contiguous()
        residual = xy[:, length:].double() - model(x).double()
        design = (scale(x) * response).double()
        gram += design.square().sum((0, 1))
        cross += (design * residual).sum((0, 1))
        rss += residual.square().sum((0, 1))
    return gram, cross, rss, len(windows) * model.backbone.pred_len


def fit_ratio(stats):
    gram, cross, _, n = stats
    keep = gram > n * MIN_MEAN_SQUARE
    result = torch.zeros_like(gram)
    result[keep] = cross[keep] / gram[keep]
    return result, ~keep


def mse(stats, coefficient):
    gram, cross, rss, n = stats
    return (rss - 2*coefficient*cross + coefficient.square()*gram).mean().item()/n


class MetricSums:
    def __init__(self, h, c):
        self.sq = torch.zeros(h, c, dtype=torch.float64)
        self.ab = torch.zeros_like(self.sq)
        self.trace = []

    def add(self, error):
        # Match finetune_compact.score: square in model dtype, accumulate in float64.
        sq = error.square()
        self.sq += sq.sum(dim=0, dtype=torch.float64)
        self.ab += error.abs().sum(dim=0, dtype=torch.float64)
        self.trace.append(sq.mean((1, 2), dtype=torch.float64).numpy())

    def finish(self):
        trace = np.concatenate(self.trace)
        sq, ab = self.sq/len(trace), self.ab/len(trace)
        return dict(mse=float(trace.mean()), mae=ab.mean().item(), channel_mse=sq.mean(0).tolist(),
                    channel_mae=ab.mean(0).tolist(), step_mse=sq.mean(1).tolist(),
                    step_mae=ab.mean(1).tolist()), trace


def evaluate(model, windows, response, ratio, candidates, batch, original=None):
    l, h, c = model.backbone.seq_len, model.backbone.pred_len, windows.shape[-1]
    sums = {k:MetricSums(h,c) for k in set(candidates.values())}
    if original is not None:
        sums['original'] = MetricSums(h,c)
    for xy in windows.split(batch):
        x, y = xy[:, :l].contiguous(), xy[:, l:]
        base, design = model(x), scale(x) * response
        for k in set(candidates.values()):
            pred = base if k == 0 else base + design * (k * ratio).float()
            sums[k].add(pred - y)
        if original is not None:
            # The archived upstream forward prints intermediate shapes.
            with contextlib.redirect_stdout(io.StringIO()):
                sums['original'].add(original(x) - y)
    done = {k:v.finish() for k,v in sums.items()}
    names = dict(candidates)
    if original is not None:
        names['original'] = 'original'
    return ({name:done[k][0] for name,k in names.items()}, {name:done[k][1] for name,k in names.items()})


def paired(traces, candidate, reference, widths):
    delta = traces[candidate] - traces[reference]
    return {'mean':float(delta.mean()), 'ci95':{str(w):bootstrap_delta(delta, w) for w in widths}}


@torch.inference_mode()
def run(gate_dir, out):
    start = time.monotonic()
    info = read_json(gate_dir/'summary.json')
    arch = ROOT/'results'/info['backbone']
    metadata = read_json(arch/'config.json')
    cfg = metadata['config']
    long = cfg['protocol'] == 'official'
    family, key = ('additive','joint') if long else ('table','table')
    weight_path = gate_dir/f'{family}.pt'
    base_path = arch/'best.pt'
    assert sha(base_path) == info['backbone_sha256']
    l, h, batch = cfg['lookback'], cfg['horizon'], cfg['batch']
    name, split = cfg['dataset'], cfg.get('ett_boundaries') or cfg['protocol']
    windows, borders, cols = load_windows(name, l, h, split, include_tail=long)
    train, valid, test = windows[:3]
    assert borders == metadata['borders'] and cols == metadata['columns']
    assert list(map(len,windows[:3])) == metadata['origin_counts'] == info['origins']
    if long:
        assert len(windows[3]) == FILES[name][1] - borders[-1] - h + 1
    assert HASHES[name] == metadata['data_sha256']
    model = GatedPredictor(build_model(cfg,len(cols)), FusionGate(family,len(cols),cfg['alpha']))
    model.load_state_dict(torch.load(weight_path, map_location='cpu', weights_only=True))
    model.eval().requires_grad_(False)
    if (out/'selection.json').exists() or (out/'summary.json').exists():
        raise FileExistsError(f'Use a fresh output directory; a locked selection already exists in {out}')
    out.mkdir(parents=True, exist_ok=True)
    response = unit_response(model)
    probe = train[[0, len(train)//2, len(train)-1], :l].contiguous()
    checks = check_identity(model, probe, response)
    print(f'{gate_dir.name}: fitting {len(train)} origins, {len(cols)} coefficients', flush=True)
    training = moments(model, train, response, batch)
    ratio, fallback = fit_ratio(training)
    validation = moments(model, valid, response, batch)
    losses = {v:mse(validation, ratio*v) for v in GRID}
    if not np.isfinite(list(losses.values())).all():
        raise ValueError('Nonfinite validation loss')
    chosen = min(GRID, key=losses.get)
    selection = {'val_mse':losses, 'selected_lambda':chosen, 'beta_over_gamma_train':ratio.tolist(),
                 'beta_over_gamma_selected':(ratio*chosen).float().tolist(),
                 'fallback_channels':[c for c,b in zip(cols,fallback.tolist()) if b],
                 'train_mse_gate':mse(training,ratio*0), 'train_mse_full':mse(training,ratio),
                 'train_design_mean_square':(training[0]/training[-1]).tolist(),
                 'config_sha256':sha(arch/'config.json'), 'data_sha256':HASHES[name],
                 'gate_sha256':sha(weight_path), 'backbone_sha256':sha(base_path),
                 'gate_checkpoint':os.path.relpath(weight_path.resolve(), ROOT),
                 'backbone':info['backbone'], 'gate_family':family, 'epsilon':EPS}
    save_json(out/'selection.json', selection)  # fit and selection fixed before evaluating either test period
    print(f'{gate_dir.name}: locked lambda={chosen:g}', flush=True)
    metrics, traces = evaluate(model, test, response, ratio, {'gate':0., 'full':1., 'selected':chosen}, batch)
    with np.load(gate_dir/'origin_mse.npz') as cache:
        archive_trace = cache[key]
    np.testing.assert_allclose(traces['gate'], archive_trace, rtol=3e-6, atol=1e-7)
    checks['max_origin_mse_vs_archive'] = float(np.max(np.abs(traces['gate']-archive_trace)))
    widths = (h, 1008 if name == 'Weather' else 168)
    intervals = {cand+'_minus_gate':paired(traces,cand,'gate',widths) for cand in ('full','selected')}
    stored = {'test_'+k:v for k,v in traces.items()}
    summary = dict(dataset=name, seed=cfg['seed'], protocol=split, lookback=l, horizon=h, gate_family=family,
                   backbone=info['backbone'], columns=cols, origins=list(map(len,windows)), borders=borders,
                   test=metrics, test_paired=intervals, checks=checks, selected_lambda=chosen,
                   environment=dict(torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads()))
    if long:
        original = build_model(cfg,len(cols)).eval().requires_grad_(False)
        original.load_state_dict(torch.load(base_path,map_location='cpu',weights_only=True))
        tail, tail_trace = evaluate(model, windows[3], response, ratio, {'gate':0.,'selected':chosen}, batch, original)
        summary.update(archived_original_test={'mse':info['old_mse'], 'mae':info['old_mae']},
                       tail=tail, tail_label_rows=[borders[-1], FILES[name][1]],
                       tail_paired={'selected_minus_'+r:paired(tail_trace,'selected',r,widths) for r in ('gate','original')})
        stored.update({'tail_'+k:v for k,v in tail_trace.items()})
    np.savez_compressed(out/'origin_mse.npz', **stored)
    summary['wall_seconds'] = time.monotonic() - start
    save_json(out/'summary.json',summary)
    print(f"{gate_dir.name}: test {metrics['gate']['mse']:.6f} -> {metrics['selected']['mse']:.6f}; {summary['wall_seconds']:.1f}s", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gate_dir', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    warnings.filterwarnings('ignore', message='Complex modules are a new feature')
    warnings.filterwarnings('ignore', message='Casting complex values to real')
    run(args.gate_dir, args.out)
