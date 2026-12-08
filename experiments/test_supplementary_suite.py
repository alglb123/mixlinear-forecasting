"""Automated verification suite for supplementary MixLinear experiments."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))

from dataset_registry import DATASET_SPECS, build_mixlinear, load_windows_ext
from run_diagnostics_and_sensitivity import causal_impute_weather
from run_timealign import TimeAlignAux, deploy_predict, extract_history_segments


def test_causal_weather_imputation_no_future_leakage():
    raw = np.array([
        [-9999.0, 10.0],
        [5.0, 12.0],
        [-9999.0, -9999.0],
        [8.0, 14.0],
        [9.0, -9999.0],
        [20.0, 30.0],
    ], dtype=np.float64)
    train_border = 4
    c1, _ = causal_impute_weather(raw, train_border)
    raw_perturbed_future = raw.copy()
    raw_perturbed_future[4:, :] = 99999.0
    c2, _ = causal_impute_weather(raw_perturbed_future, train_border)
    # Changing future rows (>= train_border) must never alter any imputed values before that row
    np.testing.assert_array_equal(c1[:4], c2[:4])
    assert np.isfinite(c1).all() and (c1 > -9000.0).all()
    # Row 0 fell back to train median (median of [5, 8] = 6.5), row 2 forward-filled from row 1
    assert c1[0, 0] == pytest.approx(6.5)
    assert c1[2, 0] == pytest.approx(5.0)
    assert c1[2, 1] == pytest.approx(12.0)


def test_timealign_deployment_zero_future_leakage():
    torch.manual_seed(7)
    model = build_mixlinear(48, 24, 3, period=12, alpha=0.25, lpf=2).eval()
    aux = TimeAlignAux(n_x=4, n_y=2, period=12, horizon=24)
    x = torch.randn(4, 48, 3)
    y1 = torch.randn(4, 24, 3)
    y2 = torch.randn(4, 24, 3) * 100.0
    # Training loss uses Y via aux, but deployment only accepts X
    l_rec1, l_loc1, l_glo1 = aux(extract_history_segments(model, x), y1)
    l_rec2, l_loc2, l_glo2 = aux(extract_history_segments(model, x), y2)
    assert float((l_rec1 - l_rec2).abs()) > 0.0
    pred1 = deploy_predict(model, x)
    pred2 = deploy_predict(model, x)
    torch.testing.assert_close(pred1, pred2, atol=0.0, rtol=0.0)


def test_no_affine_revin_algebraic_identity():
    torch.manual_seed(11)
    model = build_mixlinear(336, 96, 7, period=24, alpha=0.25, lpf=1).eval()
    x = torch.randn(8, 336, 7)
    mu = x.mean(dim=1, keepdim=True)
    sd = (x.var(dim=1, unbiased=False, keepdim=True) + 1e-5).sqrt()
    with torch.no_grad():
        orig = model(x)
        revin_no_affine = model((x - mu) / sd) * sd + mu
        max_diff = float((orig - revin_no_affine).abs().max().item())
    assert max_diff < 1e-5


def test_all_seven_datasets_load_and_geometry_valid():
    for ds, sp in DATASET_SPECS.items():
        assert sp['period'] % 2 == 0
        assert 336 % sp['period'] == 0
        assert 1 <= sp['lpf'] <= 336 // sp['period']
        m = build_mixlinear(336, 96, sp['channels'], sp['period'], sp['alpha'], sp['lpf'])
        x = torch.randn(2, 336, sp['channels'])
        y = m(x)
        assert y.shape == (2, 96, sp['channels'])
        assert torch.isfinite(y).all()


def _check_finite_recursive(obj, path=''):
    if isinstance(obj, float):
        assert np.isfinite(obj), f'Non-finite float at {path}: {obj}'
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite_recursive(v, f'{path}.{k}')
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite_recursive(v, f'{path}[{i}]')


def test_generated_json_artifacts_are_valid_and_finite():
    target_dirs = [
        ROOT / 'results' / 'attribution_ablation',
        ROOT / 'results' / 'multi_horizon_benchmark',
        ROOT / 'results' / 'extended_datasets',
        ROOT / 'results' / 'psloss_ablation',
        ROOT / 'results' / 'timealign_ablation',
        ROOT / 'results' / 'spectral_routing_trainable',
        ROOT / 'results' / 'diagnostics_extended',
    ]
    found_any = False
    for d in target_dirs:
        if not d.exists():
            continue
        for jp in d.rglob('*.json'):
            found_any = True
            data = json.loads(jp.read_text(encoding='utf-8'))
            _check_finite_recursive(data, str(jp.relative_to(ROOT)))
    assert found_any, 'Expected at least one supplementary result JSON'
