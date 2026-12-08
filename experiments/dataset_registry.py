"""Unified dataset registry, window loader, and shared helpers for all 7 benchmarks."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'upstream' / 'mixlinear') not in sys.path:
    sys.path.insert(0, str(ROOT / 'upstream' / 'mixlinear'))
if str(ROOT / 'upstream') not in sys.path:
    sys.path.insert(0, str(ROOT / 'upstream'))

import models.MixLinear as _MixLinearMod
from models.MixLinear import Model as MixLinear
from DLinear import Model as DLinear

# Silence upstream forward debug print("shape", ...) while keeping forward math identical.
_MixLinearMod.print = lambda *args, **kwargs: None


DATASET_SPECS = {
    'ETTh1': {
        'filename': 'ETTh1.csv',
        'rows': 17420,
        'channels': 7,
        'sha256': 'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066',
        'period': 24,
        'lpf': 1,
        'alpha': 0.25,
        'batch': 128,
        'lr': 0.03,
        'patience': 10,
        'seasonal_period': 24,
    },
    'ETTh2': {
        'filename': 'ETTh2.csv',
        'rows': 17420,
        'channels': 7,
        'sha256': 'a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b',
        'period': 24,
        'lpf': 2,
        'alpha': 0.25,
        'batch': 128,
        'lr': 0.02,
        'patience': 10,
        'seasonal_period': 24,
    },
    'Weather': {
        'filename': 'weather.csv',
        'rows': 52696,
        'channels': 21,
        'sha256': '34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63',
        'period': 4,
        'lpf': 1,
        'alpha': 0.25,
        'batch': 64,
        'lr': 0.02,
        'patience': 10,
        'seasonal_period': 144,
    },
    'ETTm1': {
        'filename': 'ETTm1.csv',
        'rows': 69680,
        'channels': 7,
        'sha256': '6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e',
        'period': 48,
        'lpf': 1,
        'alpha': 0.25,
        'batch': 128,
        'lr': 0.02,
        'patience': 10,
        'seasonal_period': 96,
    },
    'ETTm2': {
        'filename': 'ETTm2.csv',
        'rows': 69680,
        'channels': 7,
        'sha256': 'db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd',
        'period': 48,
        'lpf': 2,
        'alpha': 0.25,
        'batch': 128,
        'lr': 0.02,
        'patience': 10,
        'seasonal_period': 96,
    },
    'Exchange': {
        'filename': 'exchange_rate.csv',
        'rows': 7588,
        'channels': 8,
        'sha256': '48b4d9d3d508f5104162e85b9a6042e3557fde11aa9f2944eba8c0d0efc89842',
        'period': 14,
        'lpf': 1,
        'alpha': 0.25,
        'batch': 32,
        'lr': 0.01,
        'patience': 10,
        'seasonal_period': 5,
    },
    'ECL': {
        'filename': 'electricity.csv',
        'rows': 26304,
        'channels': 321,
        'sha256': '7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad',
        'period': 24,
        'lpf': 1,
        'alpha': 0.25,
        'batch': 128,
        'lr': 0.03,
        'patience': 10,
        'seasonal_period': 24,
    },
}

OFFICIAL_PRESETS = {
    'ETTh1': {96: (0.95, 1, 256), 192: (0.95, 5, 256), 336: (0.99, 2, 256), 720: (0.99, 19, 256)},
    'ETTh2': {96: (0.5, 19, 256), 192: (0.01, 19, 310), 336: (0.01, 15, 128), 720: (0.5, 19, 310)},
    # MixLinear weather.sh preset: seq_len=720, period=12 (720/12=60), lpf=1, alpha=0.5, batch=64
    'Weather': {96: (0.5, 1, 64), 192: (0.5, 1, 64), 336: (0.5, 1, 64), 720: (0.5, 1, 64)},
}


def silence_mixlinear():
    _MixLinearMod.print = lambda *args, **kwargs: None


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path: Path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


_RAW_CACHE = {}


def load_raw(name: str):
    if name in _RAW_CACHE:
        return _RAW_CACHE[name]
    spec = DATASET_SPECS[name]
    path = ROOT / 'data' / spec['filename']
    digest = sha256_file(path)
    if digest != spec['sha256']:
        raise ValueError(f'Unrecognized data version for {name}: {digest}')
    with path.open(encoding='utf-8', errors='replace') as f:
        columns = f.readline().strip().split(',')[1:]
        raw = np.loadtxt(f, delimiter=',', usecols=range(1, spec['channels'] + 1), dtype=np.float64)
    assert raw.shape == (spec['rows'], spec['channels']) and np.isfinite(raw).all()
    _RAW_CACHE[name] = (raw, columns, digest)
    return raw, columns, digest


def split_borders(name: str, split: str):
    rows = DATASET_SPECS[name]['rows']
    if split == 'official' and name.startswith('ETTh'):
        return 8640, 11520, 14400
    if split == 'official' and name.startswith('ETTm'):
        return 34560, 46080, 57600
    return int(rows * 0.7), rows - int(rows * 0.2), rows


def load_windows_ext(name: str, lookback: int, horizon: int, split: str = 'comparison',
                     *, include_tail: bool = False, raw_override: np.ndarray = None):
    if raw_override is None:
        raw, columns, digest = load_raw(name)
    else:
        spec = DATASET_SPECS[name]
        path = ROOT / 'data' / spec['filename']
        with path.open(encoding='utf-8', errors='replace') as f:
            columns = f.readline().strip().split(',')[1:]
        raw = np.asarray(raw_override, dtype=np.float64)
        digest = sha256_file(path)
    train, valid, end = split_borders(name, split)
    train_values = raw[:train]
    mean = train_values.mean(axis=0)
    sd = train_values.std(axis=0)
    sd[sd == 0] = 1.0
    z = torch.from_numpy(((raw - mean) / sd).astype(np.float32))
    windows = z.unfold(0, lookback + horizon, 1).transpose(1, 2)
    slices = [
        windows[:train - lookback - horizon + 1],
        windows[train - lookback:valid - lookback - horizon + 1],
        windows[valid - lookback:end - lookback - horizon + 1],
    ]
    if include_tail:
        rows = len(raw)
        if split != 'official' or not name.startswith('ETTh') or rows - end < horizon:
            raise ValueError('Post-test tail is only defined for official ETTh datasets')
        slices.append(windows[end - lookback:])
    return slices, [train, valid, end], columns, digest


def build_mixlinear(lookback: int, horizon: int, channels: int, period: int, alpha: float, lpf: int):
    silence_mixlinear()
    if lookback % period != 0 or period % 2 != 0 or not (1 <= lpf <= lookback // period):
        raise ValueError(f'Invalid MixLinear geometry: L={lookback}, P={period}, lpf={lpf}')
    cfg = SimpleNamespace(
        seq_len=lookback, pred_len=horizon, enc_in=channels,
        period_len=period, alpha=alpha, lpf=lpf, individual=False,
    )
    return MixLinear(cfg).float()


def build_dlinear(lookback: int, horizon: int, channels: int):
    cfg = SimpleNamespace(
        seq_len=lookback, pred_len=horizon, enc_in=channels, individual=False,
    )
    return DLinear(cfg).float()


def param_stats(model: torch.nn.Module):
    numel = sum(p.numel() for p in model.parameters())
    real_scalars = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
    bytes_cnt = sum(p.numel() * p.element_size() for p in model.parameters())
    return {'numel': int(numel), 'real_scalars': int(real_scalars), 'weight_bytes': int(bytes_cnt)}


def bootstrap_delta(delta: np.ndarray, width: int, n: int = 2000):
    rng = np.random.default_rng(5107)
    blocks = (len(delta) + width - 1) // width
    starts = rng.integers(0, len(delta), (n, blocks))
    wrapped = np.r_[delta, delta[:width]]
    sums = np.r_[0.0, np.cumsum(wrapped)]
    sizes = np.full(blocks, width)
    sizes[-1] = len(delta) - width * (blocks - 1)
    samples = (sums[starts + sizes] - sums[starts]).sum(1) / len(delta)
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]
