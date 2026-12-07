"""Replace fixed alpha with a per-channel ramp inside a frozen MixLinear."""
import json
import sys
import torch
from compact_gate import branch_outputs
from run import ROOT, build_model, load_windows
from models import MixLinear


@torch.no_grad()
def run(name):
    folder = ROOT/'results'/f'sweep_{name}_alpha0.25_H96_L336_s2023'
    cfg = json.loads((folder/'summary.json').read_text())['config']
    l,h = cfg['lookback'],cfg['horizon']
    (train,val,test),_,cols = load_windows(name,l,h,cfg['protocol'])
    model = build_model(cfg,len(cols)).eval()
    model.load_state_dict(torch.load(folder/'best.pt',weights_only=True))
    # alpha(h)=(1-u)*start + u*end. Fit box-constrained LS on training labels.
    u = torch.linspace(0,1,h,dtype=torch.double)[:,None]
    A,B,C,P,Q = torch.zeros(5,len(cols),dtype=torch.double)
    for xy in train.split(128):
        t,f = branch_outputs(model,xy[:,:l].contiguous()); d=(t-f).double(); r=(xy[:,l:]-f).double()
        s=d.square().sum(0); p=(d*r).sum(0)
        A+=(s*(1-u)**2).sum(0); B+=(s*u*(1-u)).sum(0); C+=(s*u**2).sum(0)
        P+=(p*(1-u)).sum(0); Q+=(p*u).sum(0)
    end=torch.full_like(P,cfg['alpha'])
    for _ in range(100):
        start=((P-B*end)/A.clamp_min(1e-12)).clamp(0,1)
        end=((Q-B*start)/C.clamp_min(1e-12)).clamp(0,1)
    ramp=((1-u)*start+u*end).float()
    result={'backbone':folder.name,'columns':cols,'start':start.tolist(),'end':end.tolist(),'metrics':{}}
    for split,windows in [('val',val),('test',test)]:
        for label,alpha in [('fixed',cfg['alpha']),('ramp',ramp)]:
            model.alpha=alpha; se=ae=0.
            for xy in windows.split(128):
                err=model(xy[:,:l].contiguous())-xy[:,l:]; se+=err.square().sum(dtype=torch.double).item(); ae+=err.abs().sum(dtype=torch.double).item()
            n=len(windows)*h*len(cols); result['metrics'][split+'_'+label]={'mse':se/n,'mae':ae/n}
    ref=json.loads((folder/'summary.json').read_text())['test']['mse']; assert abs(result['metrics']['test_fixed']['mse']-ref)<1e-5
    out=ROOT/'results'/'MixLinear连续门控'; out.mkdir(exist_ok=True)
    (out/(name+'.json')).write_text(json.dumps(result,indent=2)); print(name,result['metrics'],flush=True)


if __name__=='__main__':
    MixLinear.print=lambda *a:None
    torch.set_num_threads(2)
    for dataset in sys.argv[1:] or ['ETTh1','Weather']: run(dataset)
