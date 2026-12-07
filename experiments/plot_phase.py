"""Plot previously computed tests, including the matching archived MixLinear runs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[1] / 'results'
out = root/'周期残差'
metrics = json.loads((out/'metrics.json').read_text())
fig, axes = plt.subplots(1,2,figsize=(10,4),sharey=True,layout='constrained')
for ax,(d,rows) in zip(axes,metrics.items()):
    mix = json.loads((root/f'official_{d}_96_s2023'/'summary.json').read_text())['test']['mse']
    scores = [v['test']['mse'] for v in rows.values()]
    bars = ax.bar(range(5),scores,color=['#a2adb9','#8897a8','#68a6b4','#378995','#12625c'])
    ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
    ax.axhline(mix,ls='--',color='#a24b2c',label=f'MixLinear: {mix:.3f}')
    ax.set_xticks(range(5),['Repeat\nday','Recent\nlevel','+ Daily','+ Weekly','Shift-\nequivariant']); ax.set_title(d); ax.legend(loc='upper left'); ax.set_ylim(0,.92)
axes[0].set_ylabel('Test MSE (lower is better)'); fig.suptitle('Forecasting 96 hours: what helps?'); fig.savefig(out/'ablation.png',dpi=180)
