"""Hourly ETTh, lookback 720, horizon 96; all features use strictly past observations."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / '周期残差'
H = 96


def features(z, t, h):
    # t is the first unseen hour. h is zero based. Targets share an hour-of-day
    # across forecast days, but their regressors are fitted separately.
    anchor = z[t - 1]
    def past_mean(offsets):
        return sum(z[t - k] for k in offsets) / len(offsets)
    daily = 24 - h % 24
    weekly = 168 - h % 168
    return np.stack([np.ones_like(anchor), anchor,
                     past_mean(range(1, 7))-anchor, past_mean(range(1, 25))-anchor,
                     z[t-daily]-anchor, past_mean(daily+24*np.arange(7))-anchor,
                     past_mean(weekly+168*np.arange(4))-anchor], axis=-1)


def run(name):
    raw = np.loadtxt(ROOT / 'data' / (name+'.csv'), delimiter=',', skiprows=1, usecols=range(1,8))
    z = (raw-raw[:8640].mean(0))/raw[:8640].std(0)
    origins = [np.arange(lo, hi-H+1) for lo,hi in [(720,8640),(8640,11520),(11520,14400)]]
    methods = {'最近水平':4, '加日周期':6, '加日和周周期':7, '周期残差（平移等变）':7}
    errors = {m:np.zeros((2,2)) for m in ['重复昨日',*methods]}
    for h in range(H):
        X = [features(z,t,h).transpose(1,0,2) for t in origins]  # channel, origin, feature
        targets = [(z[t+h]-z[t-1]).T[:,:,None] for t in origins]
        for m in errors:
            if m in methods:
                n = methods[m]; cols = [0,2,3,4,5,6] if m == '周期残差（平移等变）' else list(range(n))
                a = X[0][:,:,cols]; at = a.swapaxes(1,2)
                # Fixed ridge penalty; intercept is not penalized.
                w = np.linalg.solve(at@a + np.diag([0]+[10]*(len(cols)-1)), at@targets[0])
            for i,t in enumerate(origins[1:],1):
                e = (X[i][:,:,cols]@w-targets[i])[:,:,0] if m in methods else (z[t-24+h%24]-z[t+h]).T
                errors[m][i-1] += [np.mean(e**2)/H, np.mean(abs(e))/H]
    return {m:{s:dict(zip(['mse','mae'],v.tolist())) for s,v in zip(['val','test'],arr)} for m,arr in errors.items()}


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    results = {d:run(d) for d in ['ETTh1','ETTh2']}
    (OUT/'metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(results,ensure_ascii=False,indent=2))
