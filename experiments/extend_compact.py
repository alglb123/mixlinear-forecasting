"""Apply the compact additive gate to an existing different-horizon MixLinear checkpoint."""
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import torch

from compact_gate import FusionGate, GatedPredictor
from finetune_compact import score, train_joint
from run import build_model, load_windows
from run_compact_gates import fit_gate, moments, read_json, save_json


def main(checkpoint_folder, out):
    original = read_json(checkpoint_folder / 'summary.json')
    cfg = original['config']
    horizon = cfg['horizon']
    windows, borders, columns = load_windows(cfg['dataset'], cfg['lookback'], horizon, cfg['protocol'])
    assert borders == original['borders'] and columns == original['columns']
    train, valid, test = windows
    backbone = build_model(cfg, len(columns)).eval().requires_grad_(False)
    path = checkpoint_folder / 'best.pt'
    backbone.load_state_dict(torch.load(path, weights_only=True))
    gate = FusionGate('additive', len(columns), cfg['alpha']).double()
    stats = moments(backbone, train, cfg['batch'])
    fit = fit_gate(gate, stats, len(train)*horizon*len(columns), cfg['seed']+9001)
    del stats
    model = GatedPredictor(backbone, gate.float(), freeze_backbone=False)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'epochs.jsonl').write_text('')
    torch.save(model.state_dict(), out / 'frozen.pt')
    history = train_joint(model, train, valid, cfg, out, 'additive')
    save_json(out / 'selection.json', {'family':'additive', 'best_epoch':history['best_epoch'],
                                      'best_val_mse':history['val_mse']})
    joint, joint_trace = score(model, test, cfg['lookback'], cfg['batch'])
    model.load_state_dict(torch.load(out / 'frozen.pt', weights_only=True))
    frozen, frozen_trace = score(model, test, cfg['lookback'], cfg['batch'])
    output = {'dataset':cfg['dataset'], 'seed':cfg['seed'], 'lookback':cfg['lookback'], 'horizon':horizon,
              'backbone':checkpoint_folder.name, 'backbone_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'borders':borders, 'origins':list(map(len, windows)), 'parameter_count':sum(p.numel() for p in gate.parameters()),
              'old_mse':original['test']['mse'], 'old_mae':original['test']['mae'], 'fit':fit,
              'epochs':history, 'frozen':frozen, 'joint':joint}
    np.savez_compressed(out / 'origin_mse.npz', frozen=frozen_trace, joint=joint_trace)
    save_json(out / 'summary.json', output)
    print(checkpoint_folder.name, 'original', output['old_mse'], 'frozen', frozen['mse'], 'joint', joint['mse'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint_folder', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--threads', default=2, type=int)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    warnings.filterwarnings('ignore', message='Complex modules are a new feature')
    main(args.checkpoint_folder, args.out)
