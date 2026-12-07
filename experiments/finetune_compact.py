"""Jointly tune an existing backbone and a trained fusion gate, starting from epoch zero."""
import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from compact_gate import FusionGate, GatedPredictor
from diagnose import bootstrap_delta
from run import ROOT, build_model, load_windows
from run_compact_gates import read_json, save_json


def load_predictor(base_weights, cfg, channels, family, calibration):
    backbone = build_model(cfg, channels)
    backbone.load_state_dict(base_weights)
    gate = FusionGate(family, channels, cfg['alpha'])
    if family == 'table':
        with torch.no_grad():
            gate.logits.copy_(torch.logit(calibration['previous_table'], eps=.005))
    else:
        gate.load_state_dict(calibration['gates'][family])
    return GatedPredictor(backbone, gate, freeze_backbone=False)


@torch.no_grad()
def score(model, windows, lookback, batch_size):
    model.eval()
    trace = []
    sums = torch.zeros(windows.shape[-1], dtype=torch.float64)
    absolute = torch.zeros_like(sums)
    for xy in windows.split(batch_size):
        error = model(xy[:, :lookback].contiguous()) - xy[:, lookback:]
        loss = error.square()
        trace.append(loss.mean((1, 2), dtype=torch.float64).numpy())
        sums += loss.sum((0, 1), dtype=torch.float64)
        absolute += error.abs().sum((0, 1), dtype=torch.float64)
    trace = np.concatenate(trace)
    count = len(windows) * (windows.shape[1] - lookback)
    return {'mse':float(trace.mean()), 'mae':absolute.mean().item()/count,
            'channel_mse':(sums/count).tolist()}, trace


def train_joint(model, train, valid, cfg, out, family):
    best_path = out / f'{family}.pt'
    optim = torch.optim.Adam([{'params':model.backbone.parameters(), 'lr':.001},
                              {'params':model.gate.parameters(), 'lr':.01}])
    batch = cfg['batch']
    length = cfg['lookback']
    n = len(train)//batch*batch
    best, best_epoch = float('inf'), 0
    history = []
    for epoch in range(9):
        loss_sum = 0.
        if epoch:
            model.train()
            generator = torch.Generator().manual_seed(cfg['seed'] + 223_117*epoch)
            for ids in torch.randperm(len(train), generator=generator)[:n].split(batch):
                xy = train[ids]
                pred = model(xy[:, :length].contiguous())
                loss = (pred - xy[:, length:]).square().mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
                loss_sum += loss.detach().item()
        metrics, _ = score(model, valid, length, batch)
        if not np.isfinite(metrics['mse']):
            raise RuntimeError(f'Nonfinite validation MSE at epoch {epoch}')
        row = {'family':family, 'epoch':epoch, 'local_time':time.strftime('%F %T'),
               'train_mse':loss_sum/(n//batch) if epoch else None, 'val_mse':metrics['mse']}
        with (out/'epochs.jsonl').open('a') as log:
            print(json.dumps(row), file=log)
        history.append(row)
        if metrics['mse'] < best:
            best, best_epoch = metrics['mse'], epoch
            tmp = best_path.with_suffix('.tmp')
            torch.save(model.state_dict(), tmp)
            tmp.replace(best_path)
        elif epoch - best_epoch >= 3:
            break
    model.load_state_dict(torch.load(best_path, weights_only=True))
    return {'best_epoch':best_epoch, 'val_mse':best, 'epochs':history}


def main(args):
    root = args.calibration
    info = read_json(root/'summary.json')
    cfg = read_json(ROOT/'results'/info['run']/'config.json')['config']
    path = ROOT/'results'/info['run']/'best.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info['backbone_sha256']
    weights = torch.load(path, weights_only=True)
    calibration = torch.load(root/'weights.pt', weights_only=True)
    origins, borders, columns = load_windows(cfg['dataset'], cfg['lookback'], cfg['horizon'], cfg.get('ett_boundaries') or cfg['protocol'])
    assert borders == info['borders'] and columns == info['columns']
    train, val, test = origins
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'epochs.jsonl').write_text('')
    histories, models = {}, {}
    # Stage-one validation locks the best compact family eligible for joint tuning.
    candidate_names = ('additive', 'drift', 'peak', 'both')
    chosen_compact = min(candidate_names, key=lambda key:info['val'][key]['mse'])
    for family in ('table', chosen_compact):
        model = load_predictor(weights, cfg, len(columns), family, calibration)
        histories[family] = train_joint(model, train, val, cfg, args.out, family)
        models[family] = model
        print(root.name, family, histories[family]['best_epoch'], histories[family]['val_mse'], flush=True)
    table_reference = info['val']['previous_table']['mse']
    validation = {'previous_table':table_reference, **{k:v['val_mse'] for k,v in histories.items()}}
    winner = min(validation, key=validation.get)
    save_json(args.out/'selection.json', {'compact_family':chosen_compact, 'val_mse':validation, 'winner':winner})
    # Original predictor was already scored on exactly these origins.
    with np.load(root/'origin_mse.npz') as cache:
        traces = {'previous_table':cache['previous_table'], 'compact_frozen':cache[chosen_compact]}
    scores = {}
    intervals = {}
    widths = (cfg['horizon'], 1008 if cfg['dataset']=='Weather' else 168)
    for family, model in models.items():
        scores[family], traces[family] = score(model, test, cfg['lookback'], cfg['batch'])
        intervals[family] = {ref:{str(w):bootstrap_delta(traces[family]-traces[ref], w) for w in widths}
                             for ref in ('previous_table', 'compact_frozen')}
    intervals[chosen_compact]['table_joint'] = {str(w):bootstrap_delta(traces[chosen_compact]-traces['table'], w) for w in widths}
    np.savez_compressed(args.out/'origin_mse.npz', **traces)
    data = dict(dataset=cfg['dataset'], seed=cfg['seed'], backbone=info['run'], backbone_sha256=info['backbone_sha256'],
                calibration=root.name, compact_family=chosen_compact, val=validation, winner=winner,
                histories=histories, test=scores, paired_ci95=intervals, batch=cfg['batch'],
                max_epochs=8, patience=3, lr_backbone=.001, lr_gate=.01, origins=info['origin_counts'])
    save_json(args.out/'summary.json', data)
    print(root.name, 'validation choice', winner, 'test', {k:v['mse'] for k,v in scores.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--threads', default=2, type=int)
    parsed = parser.parse_args()
    torch.set_num_threads(parsed.threads)
    warnings.filterwarnings('ignore', message='Complex modules are a new feature')
    main(parsed)
