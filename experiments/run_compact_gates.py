"""Fit only fusion gates, using existing trained checkpoints and a chronological evaluation."""
import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from compact_gate import FAMILIES, QUARTERS, FusionGate, branch_outputs, history_features
from diagnose import bootstrap_delta
from run import ROOT, build_model, load_windows


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


@torch.no_grad()
def moments(backbone, windows, batch_size):
    """Exact training objective per origin × quarter × channel: d² a² - 2 dr a + r²."""
    squared, cross, features = [], [], []
    constant = 0.
    length, horizon = backbone.seq_len, backbone.pred_len
    for xy in windows.split(batch_size):
        x = xy[:, :length].contiguous()
        t, f = branch_outputs(backbone, x)
        d = (t - f).unflatten(1, (QUARTERS, horizon // QUARTERS)).double()
        r = (xy[:, length:] - f).unflatten(1, (QUARTERS, horizon // QUARTERS)).double()
        squared.append(d.square().sum(2))
        cross.append((d * r).sum(2))
        constant += r.square().sum().item()
        features.append(history_features(x))
    return torch.cat(squared), torch.cat(cross), constant, torch.cat(features).double()


def feature_columns(features, gate):
    if not gate.indices:
        return None
    if len(gate.indices) == 2:
        return features
    index = gate.indices[0]
    return features[..., index:index+1]


def fit_gate(gate, stats, count, shuffle_seed):
    squared, cross, constant, all_features = stats
    features = feature_columns(all_features, gate)
    if gate.family == 'permuted':
        permutation = torch.randperm(len(all_features), generator=torch.Generator().manual_seed(shuffle_seed))
        features = features[permutation]
    if features is None:
        squared = squared.sum(0, keepdim=True)
        cross = cross.sum(0, keepdim=True)
    # Minimize the exact train MSE. The additive constant is omitted for the gradients.
    optimizer = torch.optim.LBFGS(gate.parameters(), lr=1., max_iter=50, max_eval=75,
                                  tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        a = gate(features)
        loss = ((squared * a - 2 * cross) * a).sum() / count
        loss.backward()
        return loss

    start = time.monotonic()
    optimizer.step(closure)
    loss = closure()
    state = optimizer.state[next(gate.parameters())]
    return {'train_mse': float(loss.detach()) + constant / count, 'steps': state['n_iter'],
            'closure_evaluations': state['func_evals'] + 1, 'fit_seconds': round(time.monotonic()-start, 2)}


def init_gate(name, channels, alpha, gates, table):
    gate = FusionGate(name, channels, alpha).double()
    with torch.no_grad():
        if name == 'table_both':
            gate.logits.copy_(torch.logit(table, eps=.005))
        elif name != 'additive':
            gate.channel_bias.copy_(gates['additive'].channel_bias)
            gate.quarter_offset.copy_(gates['additive'].quarter_offset)
    return gate


@torch.no_grad()
def evaluate(backbone, windows, batch_size, table, gates):
    keys = ['previous_table', *gates]
    traces = {name: [] for name in keys}
    channels = backbone.enc_in
    absolute = {name: torch.zeros(channels, dtype=torch.float64) for name in keys}
    squared = {name: torch.zeros(channels, dtype=torch.float64) for name in keys}
    h, l = backbone.pred_len, backbone.seq_len
    for xy in windows.split(batch_size):
        x, y = xy[:, :l].contiguous(), xy[:, l:]
        t, f = branch_outputs(backbone, x)
        features = history_features(x)
        difference = t - f
        alphas = {'previous_table': table.unsqueeze(0)}
        alphas.update({name:gate(feature_columns(features, gate)) for name, gate in gates.items()})
        for name, alpha in alphas.items():
            pred = f + difference * alpha.repeat_interleave(h // QUARTERS, dim=1)
            error = pred - y
            sq = error.square()
            traces[name].append(sq.mean((1, 2), dtype=torch.float64).numpy())
            absolute[name] += error.abs().sum((0, 1), dtype=torch.float64)
            squared[name] += sq.sum((0, 1), dtype=torch.float64)
    count = len(windows)*h
    traces = {name:np.concatenate(seq) for name, seq in traces.items()}
    metrics = {name:{'mse':float(np.mean(traces[name])), 'mae':absolute[name].mean().item()/count,
                     'channel_mse':(squared[name]/count).tolist()} for name in keys}
    return metrics, traces


def run_job(diagnostic, out):
    previous = read_json(diagnostic)
    folder = ROOT / 'results' / previous['mix_run']
    meta = read_json(folder/'config.json')
    cfg = meta['config']
    l, h, channels = cfg['lookback'], cfg['horizon'], len(meta['columns'])
    if previous['selected'] != 'quarter_channel' or h % QUARTERS:
        raise ValueError('Expected trained quarter-by-channel coefficients and equal forecast intervals')
    (train, valid, test), borders, columns = load_windows(cfg['dataset'], l, h, cfg.get('ett_boundaries') or cfg['protocol'])
    assert borders == previous['borders'] == meta['borders'] and columns == previous['columns']
    backbone = build_model(cfg, channels).eval().requires_grad_(False)
    backbone.load_state_dict(torch.load(folder/'best.pt', weights_only=True))
    reference = torch.tensor(previous['selected_alpha'], dtype=torch.float32)
    torch.testing.assert_close(reference[0], reference[1])
    reference = reference[0]
    out.mkdir(parents=True, exist_ok=True)
    with (out/'progress.jsonl').open('w') as log:
        def progress(stage, **metadata):
            record = {'stage':stage, 'local_time':time.strftime('%F %T'), **metadata}
            print(json.dumps(record), file=log, flush=True)
            print(cfg['dataset'], cfg['seed'], stage, metadata, flush=True)

        progress('train gate features', train_origins=len(train))
        stats = moments(backbone, train, cfg['batch'])
        gates, training = {}, {}
        for name in FAMILIES:
            gate = init_gate(name, channels, cfg['alpha'], gates, reference)
            info = fit_gate(gate, stats, len(train)*h*channels, cfg['seed']+9001)
            if not np.isfinite(info['train_mse']):
                raise RuntimeError(f'Non-finite gate fit for {name}')
            gates[name], training[name] = gate, info
            progress('fitted', family=name, **info)
        del stats
        gates = {key:gate.float().eval() for key,gate in gates.items()}
        val_scores, _ = evaluate(backbone, valid, cfg['batch'], reference, gates)
        deployable = [key for key in val_scores if key != 'permuted']
        winner = min(deployable, key=lambda key:val_scores[key]['mse'])
        weights = {k:gate.state_dict() for k,gate in gates.items()}
        checkpoint_hash = hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest()
        bundle = {'backbone_run': folder.name, 'backbone_sha256':checkpoint_hash,
                  'previous_table':reference, 'gates':weights, 'validation_choice':winner}
        tmp = out/'weights.tmp'
        torch.save(bundle, tmp)
        tmp.replace(out/'weights.pt')
        save_json(out/'selection.json', {'validation_choice':winner, 'val_mse':{k:v['mse'] for k,v in val_scores.items()}})
        progress('locked validation choice', family=winner)
        scores, traces = evaluate(backbone, test, cfg['batch'], reference, gates)
        assert abs(scores['previous_table']['mse'] - previous['test']['quarter_channel']['mse']) < 1e-6
        widths = [h, 7*(144 if cfg['dataset']=='Weather' else 24)]
        differences = {key:{'vs_previous':traces[key]-traces['previous_table'],
                            'vs_additive':traces[key]-traces['additive']} for key in gates}
        differences['both']['vs_permuted'] = traces['both']-traces['permuted']
        intervals = {key:{ref:{str(w):bootstrap_delta(delta, w) for w in widths} for ref,delta in refs.items()}
                     for key,refs in differences.items()}
        summary = {'dataset':cfg['dataset'], 'seed':cfg['seed'], 'lookback':l, 'horizon':h,
                   'run':folder.name, 'backbone_sha256':checkpoint_hash, 'data_sha256':meta['data_sha256'],
                   'baseline_diagnostic':diagnostic.name, 'borders':borders, 'columns':columns,
                   'origin_counts':list(map(len,(train,valid,test))), 'fit':training,
                   'parameter_count':{'previous_table':reference.numel(), **{k:sum(p.numel() for p in g.parameters()) for k,g in gates.items()}},
                   'val':val_scores, 'test':scores, 'validation_choice':winner, 'paired_ci95':intervals,
                   'feature_weights':{k:g.feature_weight.detach().tolist() for k,g in gates.items() if g.indices},
                   'torch':str(torch.__version__), 'threads':torch.get_num_threads()}
        np.savez_compressed(out/'origin_mse.npz', **traces)
        save_json(out/'summary.json', summary)
        progress('completed', test_mse=scores[winner]['mse'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('diagnostic', type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    warnings.filterwarnings('ignore', message='Complex modules are a new feature')
    torch.set_num_threads(args.threads)
    run_job(args.diagnostic, args.out)
