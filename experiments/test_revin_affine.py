"""Checks for the fitted RevIN reduction and reconstruction from the archived selections."""
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch

from compact_gate import FusionGate, GatedPredictor
from revin_affine import check_identity, fit_ratio, load_selected, static_core, unit_response
from run import ROOT, build_model, load_windows
from run_compact_gates import read_json


class AffineChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        warnings.filterwarnings('ignore', message='Complex modules are a new feature')

    def test_closed_form_and_unidentifiable_fallback(self):
        # An exactly solvable regression and a zero-response channel.
        d = torch.tensor([[1., 0.], [3., 0.], [-2., 0.]], dtype=torch.float64)
        y = torch.tensor([[2., 1.], [6., 8.], [-4., 2.]], dtype=d.dtype)
        ratio, fallback = fit_ratio((d.square().sum(0), (d*y).sum(0), y.square().sum(0), len(d)))
        torch.testing.assert_close(ratio, torch.tensor([2., 0.], dtype=d.dtype))
        self.assertEqual(fallback.tolist(), [False, True])

    def test_explicit_transform_and_dynamic_guard(self):
        torch.manual_seed(19)
        cfg = dict(model='MixLinear', lookback=24, horizon=12, period=4, alpha=.5, lpf=2)
        model = GatedPredictor(build_model(cfg,3), FusionGate('table',3,.5))
        with torch.inference_mode():
            model.gate.logits.copy_(torch.randn_like(model.gate.logits))
            x = torch.randn(5, cfg['lookback'], 3)
            check_identity(model,x,unit_response(model))
            model.gate = FusionGate('drift',3,.5)
            with self.assertRaises(ValueError):
                static_core(model,x)

    def test_post_test_boundaries(self):
        h, l = 336, 720
        windows, (_,_,end), _ = load_windows('ETTh2',l,h,'official',include_tail=True)
        test, tail = windows[2:]
        raw = np.loadtxt(ROOT/'data'/'ETTh2.csv',delimiter=',',skiprows=1,usecols=(1,))
        z = ((raw-raw[:8640].mean())/raw[:8640].std()).astype(np.float32)
        self.assertEqual(len(tail), len(z)-end-h+1)
        self.assertEqual(test[-1,-1,0].item(), z[end-1])
        np.testing.assert_array_equal(tail[0,:,0], z[end-l:end+h])
        np.testing.assert_array_equal(tail[-1,l:,0], z[-h:])

    def test_deployment_reloads_all_twelve_locked_selections(self):
        paths = sorted((ROOT/'results'/'仿射归一化').glob('*/selection.json'))
        self.assertEqual(len(paths), 12)
        with torch.inference_mode():
            for p in paths:
                with self.subTest(case=p.parent.name):
                    info = read_json(p.parent/'summary.json')
                    l, h = info['lookback'], info['horizon']
                    test = load_windows(info['dataset'],l,h,info['protocol'])[0][2]
                    ids = [0, len(test)//2, len(test)-1]
                    xy = test[ids]
                    model = load_selected(p)
                    error = model(xy[:, :l].contiguous()) - xy[:, l:]
                    loss = error.square().mean((1,2),dtype=torch.float64).numpy()
                    with np.load(p.parent/'origin_mse.npz') as cache:
                        np.testing.assert_allclose(loss, cache['test_selected'][ids], rtol=3e-6, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
