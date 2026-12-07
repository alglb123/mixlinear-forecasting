"""Plot paired (same-origin) test MSE differences from the aggregate artifact."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def interval(ax, row, width, y, color, marker='o', label=None):
    m = row['mean']; lo, hi = row['ci95'][str(width)]
    ax.hlines(y, lo, hi, color=color, linewidth=2)
    ax.vlines([lo,hi], y-.05, y+.05, color=color, linewidth=1)
    ax.plot(m,y,marker,markersize=6,color=color,label=label)


def main(root):
    data = json.loads((root/'aggregate.json').read_text())
    fig, (a,b) = plt.subplots(1,2,figsize=(10.3,3.8),layout='constrained')
    green, blue = '#086b65', '#245888'
    for ax in (a,b):
        ax.axvline(0,color='#575e64',ls='--',lw=1,zorder=0)
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='x',color='#e3e6e8',lw=.6)
        ax.tick_params(axis='y',length=0)
        ax.set_xlabel('Paired change in test MSE')
    a.set_title('Weather | 96 steps, three seeds',loc='left',fontsize=11)
    weather = data['short']['Weather']['test_paired']
    for y,(key,label) in enumerate([('selected_minus_joint','Add affine'),('joint_minus_frozen','Joint tuning')]):
        interval(a,weather[key],96,y,green)
    a.set_yticks([0,1],['Add affine','Joint tuning']); a.set_ylim(-.55,1.55)
    b.set_title('ETTh2 | Add affine to the gate',loc='left',fontsize=11)
    for y,h in enumerate((720,336,192)):
        row = data['long'][f'ETTh2_h{h}_s2023']
        interval(b,row['test_paired']['selected_minus_gate'],h,y+.10,blue,'o','Official test' if y==0 else None)
        interval(b,row['tail_paired']['selected_minus_gate'],h,y-.10,green,'s','Later period' if y==0 else None)
    b.set_yticks([0,1,2],['720 steps','336 steps','192 steps']); b.set_ylim(-.85,2.45)
    b.legend(frameon=False,loc='lower right',fontsize=8,ncol=2)
    fig.suptitle('Does the change travel across forecast origins?',fontsize=14,fontweight='bold')
    fig.supxlabel('Negative = lower error.  Bars: paired 95% moving-block intervals, block length = forecast horizon.',fontsize=9)
    fig.savefig(root/'paired_mse.png',dpi=175,bbox_inches='tight'); plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',nargs='?',type=Path,default=Path(__file__).resolve().parents[1]/'results'/'仿射归一化')
    main(parser.parse_args().root)
