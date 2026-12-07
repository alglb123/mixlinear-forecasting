"""Aggregate exactly the locked cases; pair seeds by timestamp, not as independent test periods."""
import argparse
from pathlib import Path

import numpy as np

from diagnose import bootstrap_delta
from run import ROOT
from run_compact_gates import read_json, save_json


def short_group(root, dataset):
    rows, base_rows, affine_deltas, joint_deltas = [], [], [], []
    for seed in (2023, 2024, 2025):
        case = f'{dataset}_s{seed}'
        source = ROOT/'results'/'改进门控'/'joint'/case
        result = read_json(root/case/'summary.json')
        rows.append(result)
        base_rows.append(read_json(ROOT/'results'/'改进门控'/case/'summary.json')['test']['previous_table'])
        with np.load(source/'origin_mse.npz') as old, np.load(root/case/'origin_mse.npz') as new:
            np.testing.assert_allclose(new['test_gate'], old['table'], rtol=3e-6, atol=1e-7)
            joint_deltas.append(old['table'] - old['previous_table'])
            affine_deltas.append(new['test_selected'] - new['test_gate'])
    levels = {k:[r['test'][k] for r in rows] for k in ('gate','full','selected')}
    levels['frozen_table'] = base_rows
    scores = {k:{m:{'mean':float(np.mean([r[m] for r in v])), 'seed_sd':float(np.std([r[m] for r in v],ddof=1))}
                 for m in ('mse','mae')} for k,v in levels.items()}
    paired = {}
    widths = (96, 1008 if dataset == 'Weather' else 168)
    for name, deltas in [('joint_minus_frozen',joint_deltas), ('selected_minus_joint',affine_deltas)]:
        by_origin = np.stack(deltas).mean(axis=0)
        paired[name] = {'mean':float(by_origin.mean()), 'ci95':{str(w):bootstrap_delta(by_origin,w) for w in widths}}
    def from_selected(k):
        return np.mean([np.array(r['test']['selected'][k])-r['test']['gate'][k] for r in rows], axis=0)
    return {'test':scores, 'lambdas':[r['selected_lambda'] for r in rows], 'test_paired':paired,
            'selected_minus_joint_channel_mse':dict(zip(rows[0]['columns'],from_selected('channel_mse').tolist())),
            'selected_minus_joint_quarter_mse':from_selected('step_mse').reshape(4,-1).mean(1).tolist()}


def long_row(result):
    def small(d):
        return {name:{m:score[m] for m in ('mse','mae')} for name,score in d.items()}
    return {'lambda':result['selected_lambda'],
            'test':small({'original':result['archived_original_test'], **result['test']}),
            'tail':small(result['tail']), 'test_paired':result['test_paired'], 'tail_paired':result['tail_paired']}


def main(root):
    grouped = {'short':{name:short_group(root,name) for name in ('Weather','ETTh1')}, 'long':{}}
    for name in ('ETTh1','ETTh2'):
        for h in (192, 336, 720):
            case = f'{name}_h{h}_s2023'
            grouped['long'][case] = long_row(read_json(root/case/'summary.json'))
    save_json(root/'aggregate.json',grouped)
    print(f"{root/'aggregate.json'}: 12 cases")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path, default=ROOT/'results'/'仿射归一化')
    main(parser.parse_args().root)
