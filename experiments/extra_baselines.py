"""Lightweight time-series baselines under the exact same train/val/test protocol."""
import math
import time
import numpy as np
import torch
from torch import nn

from dataset_registry import build_dlinear, param_stats


class RepeatLast(nn.Module):
    def __init__(self, horizon: int):
        super().__init__()
        self.horizon = horizon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, -1:, :].expand(-1, self.horizon, -1).contiguous()


class SeasonalNaive(nn.Module):
    def __init__(self, horizon: int, seasonal_period: int):
        super().__init__()
        self.horizon = horizon
        self.seasonal_period = seasonal_period

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = min(self.seasonal_period, x.shape[1])
        cycle = x[:, -p:, :]
        reps = math.ceil(self.horizon / p)
        return cycle.repeat(1, reps, 1)[:, :self.horizon, :].contiguous()


class NLinear(nn.Module):
    """Zeng et al. (AAAI 2023): last-value shift + shared Linear(L, H)."""
    def __init__(self, lookback: int, horizon: int):
        super().__init__()
        self.linear = nn.Linear(lookback, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last = x[:, -1:, :].detach()
        norm = (x - last).transpose(1, 2)
        return self.linear(norm).transpose(1, 2) + last


class RLinear(nn.Module):
    """Li et al. (2023): Reversible Instance Normalization (affine) + shared Linear(L, H)."""
    def __init__(self, lookback: int, horizon: int, channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, 1, channels))
        self.beta = nn.Parameter(torch.zeros(1, 1, channels))
        self.linear = nn.Linear(lookback, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True).detach()
        sd = (x.var(dim=1, unbiased=False, keepdim=True) + self.eps).sqrt().detach()
        xn = (x - mu) / sd * self.gamma + self.beta
        yn = self.linear(xn.transpose(1, 2)).transpose(1, 2)
        denom = torch.where(self.gamma.abs() < 1e-6, torch.full_like(self.gamma, 1e-6), self.gamma)
        return (yn - self.beta) / denom * sd + mu


class FITSLinear(nn.Module):
    """Xu et al. (ICLR 2024): complex low-pass frequency interpolation linear baseline."""
    def __init__(self, lookback: int, horizon: int, cut_freq: int = None):
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        total_len = lookback + horizon
        if cut_freq is None:
            cut_freq = min(lookback // 2 + 1, max(16, total_len // 16))
        self.cut_freq = min(cut_freq, lookback // 2 + 1)
        self.cut_out = min(total_len // 2 + 1, max(1, int(round(self.cut_freq * total_len / lookback))))
        self.freq_upsampler = nn.Linear(self.cut_freq, self.cut_out).to(torch.cfloat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True)
        sd = (x.var(dim=1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        xn = (x - mu) / sd
        spec = torch.fft.rfft(xn, dim=1)[:, :self.cut_freq, :].transpose(1, 2)  # [B, C, cut_freq]
        upsampled = self.freq_upsampler(spec).transpose(1, 2)  # [B, cut_out, C]
        padded = torch.zeros(
            x.shape[0], (self.lookback + self.horizon) // 2 + 1, x.shape[2],
            dtype=upsampled.dtype, device=x.device,
        )
        padded[:, :self.cut_out, :] = upsampled
        recon = torch.fft.irfft(padded, n=self.lookback + self.horizon, dim=1)
        recon = recon * ((self.lookback + self.horizon) / self.lookback)
        return recon[:, self.lookback:, :] * sd + mu


def build_baseline(name: str, lookback: int, horizon: int, channels: int, seasonal_period: int = 24):
    if name == 'RepeatLast':
        return RepeatLast(horizon)
    if name == 'SeasonalNaive':
        return SeasonalNaive(horizon, seasonal_period)
    if name == 'NLinear':
        return NLinear(lookback, horizon)
    if name == 'RLinear':
        return RLinear(lookback, horizon, channels)
    if name == 'DLinear':
        return build_dlinear(lookback, horizon, channels)
    if name == 'FITSLinear':
        return FITSLinear(lookback, horizon)
    raise ValueError(f'Unknown baseline: {name}')


@torch.no_grad()
def evaluate_model(model: nn.Module, windows: torch.Tensor, lookback: int, batch_size: int,
                   *, collect_channel: bool = True, collect_trace: bool = False):
    model.eval()
    channels = windows.shape[-1]
    horizon = windows.shape[1] - lookback
    sq_ch = torch.zeros(channels, dtype=torch.float64)
    ab_ch = torch.zeros(channels, dtype=torch.float64)
    trace = [] if collect_trace else None
    n_win = len(windows)
    eff_bs = max(batch_size, 256 if channels > 100 else 1024)
    for xy in windows.split(eff_bs):
        err = model(xy[:, :lookback].contiguous()) - xy[:, lookback:]
        sq = err.square()
        sq_ch += sq.sum(dim=(0, 1), dtype=torch.float64)
        ab_ch += err.abs().sum(dim=(0, 1), dtype=torch.float64)
        if collect_trace:
            trace.append(sq.mean(dim=(1, 2), dtype=torch.float64).numpy())
    denom = n_win * horizon
    res = {
        'mse': float(sq_ch.mean().item() / denom),
        'mae': float(ab_ch.mean().item() / denom),
    }
    if collect_channel:
        res['channel_mse'] = (sq_ch / denom).tolist()
        res['channel_mae'] = (ab_ch / denom).tolist()
    if collect_trace:
        return res, np.concatenate(trace)
    return res


def train_baseline(name: str, model: nn.Module, train: torch.Tensor, val: torch.Tensor, test: torch.Tensor,
                   lookback: int, batch: int, seed: int, epochs: int = 12, patience: int = 4,
                   lr: float = None, save_pt: str = None):
    start = time.perf_counter()
    if name in ('RepeatLast', 'SeasonalNaive'):
        val_m = evaluate_model(model, val, lookback, batch, collect_channel=False)
        test_m = evaluate_model(model, test, lookback, batch, collect_channel=True)
        return {
            'model': name,
            'parameters': {'numel': 0, 'real_scalars': 0, 'weight_bytes': 0},
            'epochs_run': 0,
            'best_epoch': 0,
            'best_val_mse': val_m['mse'],
            'test': test_m,
            'elapsed_seconds': round(time.perf_counter() - start, 3),
        }

    is_large_c = train.shape[-1] > 100
    if is_large_c:
        epochs = 10
        patience = 3
        if lr is None:
            lr = 0.005
    elif lr is None:
        lr = 0.005 if name == 'FITSLinear' else 0.002
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    eff_batch = max(1, min(len(train), 32 if is_large_c else max(batch, 512)))
    val_check = val[::2] if is_large_c else val
    ntrain = (len(train) // eff_batch) * eff_batch
    best_val = float('inf')
    best_epoch = 0
    best_state = None
    epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        rng = torch.Generator().manual_seed(seed + 100003 * epoch)
        batches = torch.randperm(len(train), generator=rng)[:ntrain].split(eff_batch)
        for ids in batches:
            xy = train[ids]
            loss = (model(xy[:, :lookback].contiguous()) - xy[:, lookback:]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        val_score = evaluate_model(model, val_check, lookback, batch, collect_channel=False)['mse']
        if val_score <= best_val:
            best_val = val_score
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    if is_large_c:
        best_val = evaluate_model(model, val, lookback, batch, collect_channel=False)['mse']
    if save_pt is not None:
        torch.save(best_state, save_pt)
    test_m = evaluate_model(model, test, lookback, batch, collect_channel=True)
    return {
        'model': name,
        'parameters': param_stats(model),
        'epochs_run': epoch,
        'best_epoch': best_epoch,
        'best_val_mse': float(best_val),
        'test': test_m,
        'elapsed_seconds': round(time.perf_counter() - start, 2),
    }
