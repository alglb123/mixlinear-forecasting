"""Deploy a frozen four-quarter table in the upstream model's single forward and check it."""
import argparse
import json
import statistics
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from diagnose import components
from run import ROOT, build_model, load_windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('diagnostic', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    inputs = parser.parse_args()
    diagnostic = json.loads(inputs.diagnostic.read_text())
    if diagnostic['selected'] != 'quarter_channel':
        raise ValueError('This deployment uses a static four-quarter table')
    if 'mix_checkpoint' in diagnostic:
        folder = (inputs.diagnostic.parent / diagnostic['mix_checkpoint']).resolve().parent
    else:
        folder = ROOT / 'results' / diagnostic['mix_run']
    cfg = json.loads((folder / 'summary.json').read_text())['config']
    channels, horizon, length = len(diagnostic['columns']), cfg['horizon'], cfg['lookback']
    torch.set_num_threads(1)
    base = build_model(cfg, channels).eval()
    routed = build_model(cfg, channels).eval()
    for model in (base, routed):
        model.load_state_dict(torch.load(folder / 'best.pt', weights_only=True))
    # The debug print statements are identical on both paths. Skip terminal I/O in timing.
    from models import MixLinear
    MixLinear.print = lambda *args: None
    table = torch.tensor(diagnostic['selected_alpha'][0])  # [4,C], identical across regimes
    quarter_lengths = torch.tensor([(q+1)*horizon//4 - q*horizon//4 for q in range(4)])
    routed.alpha = torch.repeat_interleave(table, quarter_lengths, dim=0).unsqueeze(0)  # [1,H,C]
    _, _, test = load_windows(cfg['dataset'], length, horizon, cfg.get('ett_boundaries') or cfg['protocol'])[0]
    x = test[torch.linspace(0, len(test)-1, 32).long(), :length].contiguous()
    timings = {}
    with torch.inference_mode():
        freq, difference = components(base, x)
        parity_error = (freq + routed.alpha*difference - routed(x)).abs().max().item()
        assert parity_error < 1e-5
        for batch in (1, 32):
            batch_x = x[:batch]
            paths = [('fixed', base), ('four_quarters', routed)]
            times = {name:[] for name, _ in paths}
            for _, model in paths:
                for _ in range(30):
                    model(batch_x)
            for iteration in range(300):
                for name, model in (paths if iteration % 2 == 0 else paths[::-1]):
                    start = time.perf_counter_ns()
                    model(batch_x)
                    times[name].append((time.perf_counter_ns() - start) / 1000)
            timings[str(batch)] = {name:{'p50_us':statistics.median(v),'p95_us':float(np.quantile(v, .95))}
                                   for name, v in times.items()}
    result = dict(diagnostic=inputs.diagnostic.name, device='cpu', threads=1, runs=300, warmup=30,
                  added_free_coefficients=table.numel(), table_bytes=table.numel()*table.element_size(),
                  expanded_alpha_bytes=routed.alpha.numel()*routed.alpha.element_size(),
                  probe_max_abs_error=parity_error, timing=timings)
    inputs.out.write_text(json.dumps(result, indent=2)); print(json.dumps(result))


if __name__ == '__main__':
    warnings.filterwarnings('ignore', message='Complex modules are a new feature')
    warnings.filterwarnings('ignore', message='Casting complex values to real')
    main()
