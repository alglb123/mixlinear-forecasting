"""Train pinned upstream predictors on chronological windows; see the experiment report."""
import argparse
import contextlib
import hashlib
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'upstream' / 'mixlinear'))
sys.path.insert(0, str(ROOT / 'upstream'))
from models.MixLinear import Model as MixLinear
from DLinear import Model as DLinear

FILES = {'ETTh1': ('ETTh1.csv', 17420, 7), 'ETTh2': ('ETTh2.csv', 17420, 7),
         'Weather': ('weather.csv', 52696, 21)}
HASHES = {'ETTh1': 'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066',
          'ETTh2': 'a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b',
          'Weather': '34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63'}


def load_windows(name, lookback, horizon, split, *, include_tail=False):
    filename, rows, channels = FILES[name]
    path = ROOT / 'data' / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f'Unrecognized data version: {path}')
    with path.open(encoding='utf-8', errors='replace') as f:
        columns = f.readline().strip().split(',')[1:]
        raw = np.loadtxt(f, delimiter=',', usecols=range(1, channels + 1))
    assert raw.shape == (rows, channels) and np.isfinite(raw).all()
    if split == 'official' and name.startswith('ETTh'):
        train, valid, end = 8640, 11520, 14400
    else:
        train, valid, end = int(rows * .7), rows - int(rows * .2), rows
    train_values = raw[:train]
    sd = train_values.std(axis=0)
    sd[sd == 0] = 1
    z = torch.from_numpy(((raw - train_values.mean(axis=0)) / sd).astype(np.float32))
    windows = z.unfold(0, lookback + horizon, 1).transpose(1, 2)
    # Indices are first history timestamps. Each entire label belongs to its split.
    slices = [windows[:train - lookback - horizon + 1],
              windows[train - lookback:valid - lookback - horizon + 1],
              windows[valid - lookback:end - lookback - horizon + 1]]
    if include_tail:
        if split != 'official' or not name.startswith('ETTh') or rows - end < horizon:
            raise ValueError('A post-test tail is only defined for official ETT with enough unused labels')
        # First label at end, last at rows-1. Reuse official training statistics.
        slices.append(windows[end - lookback:])
    return slices, [train, valid, end], columns


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', choices=['official', 'comparison'], required=True)
    p.add_argument('--dataset', choices=FILES, required=True)
    p.add_argument('--model', choices=['MixLinear', 'DLinear'], default='MixLinear')
    p.add_argument('--horizon', type=int, required=True)
    p.add_argument('--ett-boundaries', choices=['official', 'comparison'],
                   help='Override only the chronological borders for an ETT comparison')
    p.add_argument('--seed', type=int, default=2023)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--train-fraction', type=float, help='Fraction of training origins per epoch, default 1.0')
    p.add_argument('--alpha', type=float)
    p.add_argument('--lpf', type=int)
    p.add_argument('--period', type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--out', type=Path, required=True, help='New directory for one run')
    return p.parse_args()


def settings(args):
    a = vars(args).copy()
    a.pop('out')
    official = args.protocol == 'official'
    per, lp, alpha, batch, lr, patience = 24, 1, .95, 128, .03, 10
    if args.dataset == 'Weather':
        per, alpha, batch, lr = 4, .5, 64, .02
    elif args.dataset == 'ETTh2':
        alpha, lp, lr, patience = .5, 2, .02, 5
    if official:
        if args.dataset != 'Weather':
            presets = {'ETTh1': {96:(.95, 1, 256), 192:(.95, 5, 256), 336:(.99, 2, 256), 720:(.99, 19, 256)},
                       'ETTh2': {96:(.5, 19, 256), 192:(.01, 19, 310), 336:(.01, 15, 128), 720:(.5, 19, 310)}}
            alpha, lp, batch = presets[args.dataset][args.horizon]
    if args.model == 'DLinear':
        lr = .001
    a.update(lookback=720 if official else 336, batch=batch, patience=patience,
             period=per if args.period is None else args.period, alpha=alpha if args.alpha is None else args.alpha,
             lpf=lp if args.lpf is None else args.lpf, lr=lr if args.lr is None else args.lr,
             train_fraction=args.train_fraction if args.train_fraction is not None else 1.)
    return a


def predict_metrics(model, windows, lookback, batch, indices=None):
    model.eval()
    if indices is None:
        indices = torch.arange(len(windows)).split(batch)
    squared = torch.zeros(windows.shape[-1], dtype=torch.float64)
    absolute = torch.zeros_like(squared)
    count = 0
    with torch.no_grad():
        for ids in indices:
            xy = windows[ids]
            error = model(xy[:, :lookback].contiguous()) - xy[:, lookback:]
            squared += error.square().sum(dim=(0, 1), dtype=torch.float64)
            absolute += error.abs().sum(dim=(0, 1), dtype=torch.float64)
            count += error.shape[0] * error.shape[1]
    return {'mse': (squared / count).mean().item(), 'mae': (absolute / count).mean().item(),
            'channel_mse': (squared / count).tolist(), 'channel_mae': (absolute / count).tolist()}


def build_model(a, channels):
    cfg = SimpleNamespace(seq_len=a['lookback'], pred_len=a['horizon'], enc_in=channels,
                          period_len=a['period'], alpha=a['alpha'], lpf=a['lpf'], individual=False)
    if a['model'] == 'MixLinear':
        if cfg.seq_len % cfg.period_len or cfg.period_len % 2 or not 1 <= cfg.lpf <= cfg.seq_len // cfg.period_len:
            raise ValueError('Upstream requires even period dividing lookback and lpf in [1,L/P]')
        return MixLinear(cfg).float()
    return DLinear(cfg).float()


def run(args):
    a = settings(args)
    if not (0 < a['train_fraction'] <= 1) or not 0 <= a['alpha'] <= 1 or a['epochs'] < 1:
        raise ValueError('Invalid experimental settings')
    torch.set_num_threads(a['threads'])
    torch.manual_seed(a['seed'])
    np.random.seed(a['seed'])
    official = a['protocol'] == 'official'
    L, H, B = a['lookback'], a['horizon'], a['batch']
    if a['ett_boundaries'] and (official or not a['dataset'].startswith('ETTh')):
        raise ValueError('--ett-boundaries applies only to an ETT comparison')
    (train, val, test), borders, columns = load_windows(a['dataset'], L, H, a['ett_boundaries'] or a['protocol'])
    m = build_model(a, len(columns))
    # Model has no stochastic layers. In the comparison use exactly the same windows
    # in the same order for different models, even if initializers consume RNG differently.
    ntrain = int(len(train) * a['train_fraction']) // B * B
    if not ntrain:
        raise ValueError('No complete training batch')
    if official and a['train_fraction'] != 1:
        raise ValueError('The official track uses all training windows (drop_last=True)')
    opt = torch.optim.Adam(m.parameters(), lr=a['lr'])
    if official or a['model'] == 'MixLinear':
        # Upstream constructs this even under type3, which initializes lr and beta1.
        # Under type3 it never calls scheduler.step().
        torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a['lr'], epochs=a['epochs'],
                                            steps_per_epoch=ntrain // B, pct_start=.3)
    args.out.mkdir(parents=True, exist_ok=False)
    counts = {'numel': sum(p.numel() for p in m.parameters()),
              'real_scalars': sum(p.numel() * (2 if p.is_complex() else 1) for p in m.parameters()),
              'weight_bytes': sum(p.numel() * p.element_size() for p in m.parameters())}
    meta = dict(config=a, borders=borders, origin_counts=list(map(len, (train, val, test))),
                train_origins_per_epoch=ntrain, columns=columns, data_sha256=HASHES[a['dataset']],
                parameters=counts, environment=dict(torch=str(torch.__version__), numpy=np.__version__,
                python=platform.python_version(), machine=platform.machine(), device='cpu'))
    (args.out / 'config.json').write_text(json.dumps(meta, indent=2))
    start = time.perf_counter()
    best, best_epoch = float('inf'), 0
    with open(os.devnull, 'w') as quiet, (args.out / 'epochs.jsonl').open('w') as log:
        for epoch in range(1, a['epochs'] + 1):
            if official:
                batches = DataLoader(range(len(train)), batch_size=B, shuffle=True, drop_last=True)
                val_batches = DataLoader(range(len(val)), batch_size=B, shuffle=True, drop_last=True)
            else:
                rng = torch.Generator().manual_seed(a['seed'] + 100003 * epoch)
                batches = torch.randperm(len(train), generator=rng)[:ntrain].split(B)
                val_batches = None
            m.train()
            total = 0.
            lr = opt.param_groups[0]['lr']
            # Suppress the upstream MixLinear's two debug prints per forward.
            with contextlib.redirect_stdout(quiet):
                for ids in batches:
                    xy = train[ids]
                    loss = (m(xy[:, :L].contiguous()) - xy[:, L:]).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    total += loss.item()
                score = predict_metrics(m, val, L, B, val_batches)['mse']
            if not np.isfinite(score):
                raise RuntimeError(f'Nonfinite validation MSE at epoch {epoch}')
            log.write(json.dumps(dict(epoch=epoch, lr=lr, train_mse=total/(ntrain//B), val_mse=score)) + '\n')
            log.flush()
            if score <= best:
                best, best_epoch = score, epoch
                torch.save(m.state_dict(), args.out / 'best.pt')
            if official:
                # The upstream unshuffled test loader still draws a DataLoader base seed.
                # Preserve the RNG advance without reading test labels in model selection.
                torch.empty((), dtype=torch.int64).random_()
            if epoch - best_epoch >= a['patience']:
                break
            if official or a['model'] == 'MixLinear':
                opt.param_groups[0]['lr'] = a['lr'] * .8 ** max(0, epoch - 3)
        m.load_state_dict(torch.load(args.out / 'best.pt', weights_only=True))
        with contextlib.redirect_stdout(quiet):
            scores = predict_metrics(m, test, L, B)
    report = dict(**meta, epochs_run=epoch, best_epoch=best_epoch, best_val_mse=best, test=scores,
                  elapsed_seconds=round(time.perf_counter()-start, 2))
    tmp = args.out / 'summary.tmp'
    tmp.write_text(json.dumps(report, indent=2)); tmp.replace(args.out / 'summary.json')
    print(args.out.name, best_epoch, scores['mse'], scores['mae'], report['elapsed_seconds'], flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore', message='Complex modules are a new feature')
    warnings.filterwarnings('ignore', message='Casting complex values to real')
    run(parse_args())
