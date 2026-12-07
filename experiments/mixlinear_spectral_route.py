"""Frozen MixLinear input-routing ablation. Fit every 4C output gate on train only."""
import argparse
import json
import torch
from compact_gate import branch_outputs
from run import ROOT, build_model, load_windows


def routes(model, x, variants):
    mu = x.mean(1, keepdim=True)
    centered = x - mu
    t, f = branch_outputs(model, x)
    # Both centered branches are linear: T(x - p) = T(x) - T(p).
    spec = torch.fft.rfft(centered, dim=1)
    for name in variants:
        if name == 'original':
            yield name,t,f
            continue
        mode,k = name.split(':'); k = int(k)
        band = torch.zeros_like(spec)
        if mode == 'low': band[:,1:k+1] = spec[:,1:k+1]
        else:
            ids = spec[:,1:].abs().topk(k,dim=1).indices+1
            band.scatter_(1,ids,spec.gather(1,ids))
        p = torch.fft.irfft(band,n=x.shape[1],dim=1)
        tp,fp = branch_outputs(model,p)
        # Keep the original DC level exactly once in the convex combination.
        yield name,t-tp+p.mean(1,keepdim=True),mu+fp-p.mean(1,keepdim=True)


@torch.inference_mode()
def run(dataset,seed):
    folder = ROOT/'results'/(f'sweep_{dataset}_alpha0.25_H96_L336_s2023' if seed==2023 else f'confirm_{dataset}_MixLinear_96_s{seed}')
    cfg=json.loads((folder/'summary.json').read_text())['config']; l,h=cfg['lookback'],cfg['horizon']
    (train,val,test),_,cols=load_windows(dataset,l,h,cfg['protocol']); c=len(cols)
    model=build_model(cfg,c).eval(); model.load_state_dict(torch.load(folder/'best.pt',weights_only=True))
    names=['original']+[f'{mode}:{k}' for mode in ('low','peak') for k in (1,2,4)]
    # Each gate has exactly the same capacity and fitting objective.
    moments={key:torch.zeros(2,4,c,dtype=torch.float64) for key in names}
    for xy in train.split(128):
        for key,t,f in routes(model,xy[:,:l].contiguous(),names):
            d=(t-f).unflatten(1,(4,h//4)).double(); r=(xy[:,l:]-f).reshape_as(d).double()
            moments[key][0]+=(r*d).sum((0,2)); moments[key][1]+=d.square().sum((0,2))
    tables={k:torch.where(b>1e-12,(a/b.clamp_min(1e-12)).clamp(0,1),cfg['alpha']).float() for k,(a,b) in moments.items()}
    def score(windows,keys):
        sums={k:[0.,0.] for k in keys}
        for xy in windows.split(128):
            for k,t,f in routes(model,xy[:,:l].contiguous(),keys):
                e=f+tables[k].repeat_interleave(h//4,dim=0)*(t-f)-xy[:,l:]; sums[k][0]+=e.square().sum(dtype=torch.double).item(); sums[k][1]+=e.abs().sum(dtype=torch.double).item()
        return {k:dict(zip(('mse','mae'),(a/(len(windows)*h*c) for a in v))) for k,v in sums.items()}
    valid=score(val,names); winners=[min((k for k in names if k.startswith(mode)),key=lambda k:valid[k]['mse']) for mode in ('low','peak')]; best=min(names,key=lambda k:valid[k]['mse']); scores=score(test,['original',*winners]);
    ref=json.loads((ROOT/'results'/'改进门控'/f'{dataset}_s{seed}'/'summary.json').read_text())['test']['previous_table']['mse']; assert abs(scores['original']['mse']-ref)<1e-5
    result=dict(backbone=folder.name,validation=valid,validation_winner=best,test=scores,alpha={k:v.tolist() for k,v in tables.items()},columns=cols)
    out=ROOT/'results'/'MixLinear频谱路由'; out.mkdir(exist_ok=True); (out/f'{dataset}_s{seed}.json').write_text(json.dumps(result,indent=2)); print(dataset,seed,best,scores,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--datasets',nargs='+',default=['ETTh1','Weather']); p.add_argument('--seeds',nargs='+',type=int,default=[2023]); args=p.parse_args(); torch.set_num_threads(2)
    for d in args.datasets:
        for seed in args.seeds: run(d,seed)
