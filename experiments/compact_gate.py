"""Compact fusion gates for a frozen upstream MixLinear checkpoint."""
import math

import torch
from torch import nn
from torch.nn import functional as F


QUARTERS = 4
FAMILIES = ('additive', 'drift', 'peak', 'both', 'permuted', 'table_both')
FEATURES = {'additive': (), 'drift': (0,), 'peak': (1,), 'both': (0, 1),
            'permuted': (0, 1), 'table_both': (0, 1), 'table': ()}


def history_features(x, indices=(0, 1)):
    """Window-local, per-channel features, in the requested order, shape [B,C,K]."""
    features = []
    if 0 in indices:
        middle = x.shape[1] // 2
        drift = (x[:, middle:].mean(1) - x[:, :middle].mean(1)).abs()
        features.append(drift / x.std(1, unbiased=False).clamp_min(1e-6))
    if 1 in indices:
        centered = x - x.mean(1, keepdim=True)
        power = torch.fft.rfft(centered, dim=1)[:, 1:].abs().square()
        features.append(power.amax(1) / power.sum(1).clamp_min(1e-12))
    return torch.stack(features, dim=-1) if features else None


def branch_core(backbone, x):
    """Two bias-free linear branches, without input centering or output mean restoration."""
    batch, length, channels = x.shape
    signal = x.transpose(1, 2)
    smooth = backbone.conv1d(signal.reshape(-1, 1, length)).reshape_as(signal)
    series = (signal + smooth).reshape(batch, channels, -1, backbone.period_len).transpose(2, 3)

    side = backbone.sqrt_seg_num_x
    time = F.pad(series, (0, side * side - series.shape[-1])).unflatten(-1, (side, side))
    time = backbone.TLinear1(time).transpose(-1, -2)
    time = backbone.TLinear2(time).transpose(-1, -2).flatten(-2)
    spectrum = torch.fft.fft(series, dim=-1)[..., :backbone.lpf]
    freq = torch.fft.ifft(backbone.FLinear2(backbone.FLinear1(spectrum)), dim=-1).real

    def forecast(branch):
        flat = branch.transpose(2, 3).reshape(batch, channels, -1).transpose(1, 2)
        return flat[:, :backbone.pred_len]

    return forecast(time), forecast(freq)


def branch_outputs(backbone, x):
    """Original checkpoint path: expose both predictions including the history mean."""
    mean = x.mean(1, keepdim=True)
    time, freq = branch_core(backbone, x - mean)
    return time + mean, freq + mean


class FusionGate(nn.Module):
    def __init__(self, family, channels, initial_alpha):
        super().__init__()
        self.family = family
        self.indices = FEATURES[family]
        logit = math.log(initial_alpha / (1 - initial_alpha))
        if family in ('table', 'table_both'):
            self.logits = nn.Parameter(torch.full((QUARTERS, channels), logit))
        else:
            self.channel_bias = nn.Parameter(torch.full((channels,), logit))
            self.quarter_offset = nn.Parameter(torch.zeros(QUARTERS))
        if self.indices:
            self.feature_weight = nn.Parameter(torch.zeros(len(self.indices)))

    def forward(self, features=None):
        if self.family in ('table', 'table_both'):
            base = self.logits
        else:
            offsets = self.quarter_offset - self.quarter_offset.mean()
            base = self.channel_bias[None, :] + offsets[:, None]
        logits = base.unsqueeze(0)
        if self.indices:
            effect = (features * self.feature_weight).sum(-1)
            logits = logits + effect.unsqueeze(1)
        return logits.sigmoid()


class GatedPredictor(nn.Module):
    """Inference accepts only history. Learnable gate and frozen weights share a single pass."""
    def __init__(self, backbone, gate, *, freeze_backbone=True):
        super().__init__()
        self.backbone = backbone.requires_grad_(not freeze_backbone)
        self.gate = gate
        if backbone.pred_len % QUARTERS:
            raise ValueError('This experiment uses four equal forecast intervals')

    def forward(self, history):
        time, freq = branch_outputs(self.backbone, history)
        alpha = self.gate(history_features(history, self.gate.indices))
        per_step = alpha.repeat_interleave(self.backbone.pred_len // QUARTERS, dim=1)
        return freq + (time - freq) * per_step
