"""ECL transfer experiment; no test tuning. Place the pinned TSLib CSV in data/ first."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import run as base
from compact_gate import branch_outputs, FusionGate, GatedPredictor
from finetune_compact import score, train_joint


@torch.no_grad()
def fit_table(net, windows, l, h, c, alpha, batch):
    num,den=torch.zeros(2,4,c,dtype=torch.float64)
    for xy in windows.split(batch):
        t,f=branch_outputs(net,xy[:,:l].contiguous()); d=(t-f).unflatten(1,(4,h//4)).double()
        num+=(d*(xy[:,l:]-f).reshape_as(d)).sum((0,2)); den+=d.square().sum((0,2))
    return torch.where(den>1e-12,(num/den.clamp_min(1e-12)).clamp(0,1),alpha).float()


def main(args):
    path=base.ROOT/'data/electricity.csv'
    if not path.is_file(): raise SystemExit(f'Missing TSLib electricity.csv: {path}')
    # load_windows checks shape, finite values and the recorded digest. The digest
    # fingerprints this run; do not interpret it as authentication of the source.
    base.FILES['ECL']=(path.name,26304,321); base.HASHES['ECL']=hashlib.sha256(path.read_bytes()).hexdigest()
    job=args.out/f'H{args.horizon}_s{args.seed}'; job.mkdir(parents=True,exist_ok=False)
    opt=SimpleNamespace(protocol='comparison',dataset='ECL',model='MixLinear',horizon=args.horizon,ett_boundaries=None,
        seed=args.seed,threads=2,epochs=30,train_fraction=1.,alpha=.25,lpf=1,period=24,lr=.03,out=job/'backbone')
    base.run(opt); meta=json.loads((opt.out/'summary.json').read_text()); cfg=meta['config']; l,h,c=336,args.horizon,321
    (train,val,test),_,_=base.load_windows('ECL',l,h,'comparison'); net=base.build_model(cfg,c); net.load_state_dict(torch.load(opt.out/'best.pt',weights_only=True)); net.eval()
    table=fit_table(net,train,l,h,c,cfg['alpha'],16); net.alpha=table.repeat_interleave(h//4,0); from models import MixLinear
    MixLinear.print=lambda *a:None
    frozen,_=score(net,test,l,16); gate=FusionGate('table',c,cfg['alpha']); gate.logits.data.copy_(torch.logit(table,eps=.005))
    model=GatedPredictor(net,gate,freeze_backbone=False); history=train_joint(model,train,val,cfg,job,'table'); joint,_=score(model,test,l,16)
    (job/'comparison.json').write_text(json.dumps(dict(fixed=meta['test'],frozen=frozen,joint=joint,best_joint_epoch=history['best_epoch'],sha256=base.HASHES['ECL']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--horizon',type=int,choices=[48,96,192,336],default=96);p.add_argument('--seed',type=int,default=2023);p.add_argument('--out',type=Path,default=base.ROOT/'results/ECL');main(p.parse_args())
