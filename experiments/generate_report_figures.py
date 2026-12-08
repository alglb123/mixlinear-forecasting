"""Generate all 11 publication-grade 300-DPI Chinese figures for the course report."""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))

from compact_gate import FusionGate, GatedPredictor, branch_outputs
from dataset_registry import DATASET_SPECS, build_mixlinear, load_windows_ext, read_json, silence_mixlinear

silence_mixlinear()

FONT_PATHS = [
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
    '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
]


def setup_fonts():
    for fp in FONT_PATHS:
        if Path(fp).is_file():
            font_manager.fontManager.addfont(fp)
    plt.rcParams.update({
        'font.sans-serif': ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'WenQuanYi Zen Hei', 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linestyle': '--',
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.labelsize': 10,
        'legend.fontsize': 8.5,
    })


COLORS = {
    'NLinear': '#6c757d',
    'RLinear': '#457b9d',
    'DLinear': '#e76f51',
    'FITSLinear': '#8e44ad',
    'MixLinear_Fixed': '#264653',
    'MixLinear_FrozenTable': '#2a9d8f',
    'MixLinear_JointTable': '#d62828',
    'MixLinear_JointCompact': '#f4a261',
}


def fig01_7datasets_multi_horizon(fig_dir: Path):
    b_main = read_json(ROOT / 'results' / 'multi_horizon_benchmark' / 'leaderboard.json')
    b_ext = read_json(ROOT / 'results' / 'extended_datasets' / 'leaderboard.json')
    all_ds = {}
    all_ds.update(b_main['datasets'])
    all_ds.update(b_ext['datasets'])
    order = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'Exchange', 'ECL']
    methods = ['NLinear', 'RLinear', 'DLinear', 'FITSLinear', 'MixLinear_Fixed', 'MixLinear_FrozenTable', 'MixLinear_JointTable']
    labels = {
        'NLinear': 'NLinear', 'RLinear': 'RLinear', 'DLinear': 'DLinear', 'FITSLinear': 'FITSLinear',
        'MixLinear_Fixed': 'MixLinear (原版固定α)', 'MixLinear_FrozenTable': 'MixLinear + 冻结门控',
        'MixLinear_JointTable': 'MixLinear + 联合门控',
    }

    fig, axes = plt.subplots(2, 4, figsize=(17, 8.2))
    axes_flat = axes.flatten()
    rel_gains = []

    for idx, ds in enumerate(order):
        ax = axes_flat[idx]
        ds_d = all_ds.get(ds, {}).get('horizons', {})
        hs = sorted([int(h) for h in ds_d.keys()])
        for m in methods:
            ys = [ds_d[str(h)]['methods'][m]['mse_mean'] for h in hs]
            lw = 2.4 if 'JointTable' in m else (1.9 if 'MixLinear' in m else 1.4)
            ls = '-' if 'MixLinear' in m else '--'
            mk = 'o' if 'MixLinear' in m else 's'
            ax.plot(hs, ys, marker=mk, lw=lw, ls=ls, color=COLORS[m], label=labels[m], markersize=4.5)
        ax.set_title(f'{ds} ({DATASET_SPECS[ds]["channels"]}变量)')
        ax.set_xticks(hs)
        ax.set_xlabel('预测步长 H')
        ax.set_ylabel('测试 MSE (越低越好)')
        if '48' in ds_d or hs:
            avg_fix = all_ds[ds]['avg_4h']['MixLinear_Fixed']['mse_mean']
            avg_jnt = all_ds[ds]['avg_4h']['MixLinear_JointTable']['mse_mean']
            rel_gains.append((ds, 100.0 * (avg_fix - avg_jnt) / avg_fix))

    # Subplot 8: 4-horizon average relative improvement vs Fixed MixLinear & DLinear
    ax8 = axes_flat[7]
    names = [x[0] for x in rel_gains]
    vals_vs_fix = [x[1] for x in rel_gains]
    vals_vs_dl = [
        100.0 * (all_ds[ds]['avg_4h']['DLinear']['mse_mean'] - all_ds[ds]['avg_4h']['MixLinear_JointTable']['mse_mean'])
        / all_ds[ds]['avg_4h']['DLinear']['mse_mean']
        for ds in names
    ]
    x = np.arange(len(names))
    w = 0.36
    ax8.bar(x - w / 2, vals_vs_fix, width=w, color='#2a9d8f', label='相对原版固定α下降 (%)')
    ax8.bar(x + w / 2, vals_vs_dl, width=w, color='#e76f51', label='相对 DLinear 下降 (%)')
    ax8.axhline(0.0, color='black', lw=0.8)
    ax8.set_xticks(x)
    ax8.set_xticklabels(names, rotation=25, ha='right', fontsize=8.5)
    ax8.set_ylabel('四步长平均 MSE 相对改善 (%)')
    ax8.set_title('7 数据集平均相对改善幅度')
    ax8.legend(loc='upper right', fontsize=7.5)

    handles, leg_labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 0.99), frameon=True)
    fig.suptitle('图1：7大基准数据集 × 4预测步长（H=48, 96, 192, 336）全景 MSE 对比', fontsize=13.5, fontweight='bold', y=1.03)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_dir / 'fig01_7datasets_multi_horizon.png', bbox_inches='tight')
    plt.close(fig)


def fig02_attribution_ablation_ci(fig_dir: Path):
    agg = read_json(ROOT / 'results' / 'attribution_ablation' / 'aggregate.json')
    datasets = [d for d in ('Weather', 'ETTh1', 'ETTh2') if d in agg]
    variants = [
        ('fixed_frozen', '1.固定α=0.25(冻结)'),
        ('fixed_backbone_ft', '2.固定α+微调骨干'),
        ('additive_frozen', '3.冻结+紧凑加法门'),
        ('table_frozen', '4.冻结+4×C表门'),
        ('gate_sgd_from_init', '5.冻结+Adam学门(初值)'),
        ('gate_sgd_from_closed', '6.冻结+Adam微调门'),
        ('backbone_only_locked_gate', '7.锁门+只调骨干'),
        ('joint_additive', '8.联合微调(紧凑门)'),
        ('joint_table', '9.联合微调(4×C表)'),
    ]
    fig, axes = plt.subplots(2, len(datasets), figsize=(5.4 * len(datasets), 8.2))
    if len(datasets) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col, ds in enumerate(datasets):
        ax_top = axes[0, col]
        vd = agg[ds]['variants']
        y_pos = np.arange(len(variants))
        means = [vd[k]['test_mse_mean'] for k, _ in variants]
        stds = [vd[k]['test_mse_std'] for k, _ in variants]
        bar_cols = ['#6c757d', '#8d99ae', '#52b788', '#2a9d8f', '#4ea8de', '#48bfe3', '#f4a261', '#e76f51', '#d62828']
        ax_top.barh(y_pos, means, xerr=stds, color=bar_cols, alpha=0.9, height=0.68, capsize=3)
        ax_top.set_yticks(y_pos)
        ax_top.set_yticklabels([lbl for _, lbl in variants] if col == 0 else [], fontsize=8.5)
        ax_top.invert_yaxis()
        ax_top.set_xlabel('3种子测试 MSE 均值 (±std)')
        ax_top.set_title(f'{ds}：9组等预算归因消融 (H=96)')
        xmin = min(means) - 0.06 * (max(means) - min(means) + 1e-6)
        hi_max = max(m + s for m, s in zip(means, stds))
        span = (hi_max - xmin) + 1e-6
        xmax = hi_max + 0.36 * span
        ax_top.set_xlim(xmin, xmax)
        for i, (m, s) in enumerate(zip(means, stds)):
            ax_top.text(m + s + 0.018 * span, i, f'{m:.5f}', va='center', fontsize=7.6)

        ax_bot = axes[1, col]
        ci_d = agg[ds]['paired_seed_mean_ci95']
        pair_specs = [
            ('fixed_backbone_ft_minus_fixed_frozen', '仅微调骨干 vs 原固定'),
            ('table_frozen_minus_fixed_frozen', '纯静态门 vs 原固定'),
            ('backbone_only_locked_gate_minus_table_frozen', '锁门调骨干 vs 静态门'),
            ('joint_table_minus_backbone_only_locked_gate', '门协同微调 vs 锁门调骨干'),
            ('joint_table_minus_table_frozen', '联合微调 vs 静态门'),
            ('joint_table_minus_fixed_frozen', '总改善(联合 vs 原固定)'),
        ]
        yp = np.arange(len(pair_specs))
        for i, (pk, plbl) in enumerate(pair_specs):
            entry = ci_d[pk]
            mu = entry['mean']
            w_key = str(1008 if ds == 'Weather' else 168)
            lo, hi = entry['ci95'][w_key]
            c = '#2a9d8f' if hi < 0 else ('#d62828' if lo > 0 else '#6c757d')
            ax_bot.errorbar(mu, i, xerr=[[mu - lo], [hi - mu]], fmt='o', color=c, ecolor=c, elinewidth=2.0, capsize=4, markersize=5.5)
            ax_bot.text(hi, i, f' {mu:+.5f}', va='center', fontsize=7.8)
        ax_bot.axvline(0.0, color='black', ls='--', lw=1.0)
        ax_bot.set_yticks(yp)
        ax_bot.set_yticklabels([p[1] for p in pair_specs] if col == 0 else [], fontsize=8.5)
        ax_bot.invert_yaxis()
        ax_bot.margins(x=0.22)
        ax_bot.set_xlabel('配对 ΔMSE（负值=改善，1周块95% CI）')
        ax_bot.set_title(f'{ds}：配对增量分步拆解')

    fig.suptitle('图2：联合微调收益的严格等预算归因消融与配对时间块 Bootstrap 95% 置信区间', fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / 'fig02_attribution_ablation_ci.png', bbox_inches='tight')
    plt.close(fig)


def fig03_gate_heatmaps_and_physics(fig_dir: Path):
    cell = read_json(ROOT / 'results' / 'multi_horizon_benchmark' / 'cells' / 'Weather_H96_s2023' / 'summary.json')
    phys = read_json(ROOT / 'results' / 'diagnostics_extended' / 'gate_granularity_physics.json')['physics_correlation']
    jt_alpha = np.array(cell['methods']['MixLinear_JointTable']['joint_table_alpha'])  # [4, 21]
    cols = [
        c.replace('W/m\ufffd', 'W/m2').replace('\ufffdmol/m\ufffd/s', 'umol/m2/s')
        for c in cell['columns']
    ]

    fig = plt.figure(figsize=(16.5, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0])

    ax1 = fig.add_subplot(gs[0])
    im = ax1.imshow(jt_alpha.T, aspect='auto', cmap='RdYlBu_r', vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(4))
    ax1.set_xticklabels(['Q1\n(1-24)', 'Q2\n(25-48)', 'Q3\n(49-72)', 'Q4\n(73-96)'])
    ax1.set_yticks(range(len(cols)))
    ax1.set_yticklabels([c[:16] for c in cols], fontsize=8)
    ax1.set_title(r'Weather 21变量×4区间时域权重 $\alpha_{q,c}$' + '\n(越红越偏重时域，越蓝越偏重频域)')
    for q in range(4):
        for c in range(len(cols)):
            val = jt_alpha[q, c]
            ax1.text(q, c, f'{val:.2f}', ha='center', va='center', fontsize=6.8,
                     color='white' if (val < 0.28 or val > 0.72) else 'black')
    fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03)

    # Weather scatter: peak energy ratio vs joint_alpha_bar
    ax2 = fig.add_subplot(gs[1])
    pw = phys['Weather']
    xw = np.array(pw['mean_peak_energy_ratio'])
    yw = np.array(pw['joint_alpha_bar'])
    ax2.scatter(xw, yw, c='#264653', s=45, alpha=0.85, edgecolors='white')
    m, b = np.polyfit(xw, yw, 1)
    xs = np.linspace(xw.min(), xw.max(), 50)
    ax2.plot(xs, m * xs + b, color='#d62828', lw=1.8, ls='--')
    w_offsets = {
        'p': (-16, -11), 'raining': (5, 4), 'T': (-18, -8),
        'rh': (6, -6), 'wv': (6, 3), 'OT': (6, 3), 'rho': (5, 5), 'max.': (-18, -11),
    }
    for i, name in enumerate(pw['columns']):
        if any(k in name for k in ('p (mbar)', 'raining', 'T (degC)', 'rh', 'wv', 'OT', 'rho', 'max. wv')):
            tag = name.split(' ')[0]
            off = w_offsets.get(tag, (4, 3))
            lbl = 'max.wv' if tag == 'max.' else tag
            ax2.annotate(lbl, (xw[i], yw[i]), fontsize=7.5, xytext=off, textcoords='offset points')
    cw = pw['corr_joint_vs_peak']
    ax2.set_title(f'Weather 通道主峰频谱能量占比 vs 平均时域权重\nPearson r={cw["pearson_r"]:.3f} (p={cw["pearson_p"]:.3g}), Spearman ρ={cw["spearman_rho"]:.3f}')
    ax2.set_xlabel('训练集历史谱峰能量占比 (周期性强→大)')
    ax2.set_ylabel('学到的通道平均时域权重 α_c')

    # ECL scatter: daily_acf vs joint_alpha_bar (321 channels)
    ax3 = fig.add_subplot(gs[2])
    pe = phys['ECL']
    xe = np.array(pe['daily_acf'])
    ye = np.array(pe['joint_alpha_bar'])
    ax3.scatter(xe, ye, c='#2a9d8f', s=18, alpha=0.6, edgecolors='none')
    m2, b2 = np.polyfit(xe, ye, 1)
    xs2 = np.linspace(xe.min(), xe.max(), 50)
    ax3.plot(xs2, m2 * xs2 + b2, color='#d62828', lw=1.8, ls='--')
    ce = pe['corr_joint_vs_acf']
    ax3.set_title(f'ECL 321通道日周期自相关 vs 平均时域权重\nPearson r={ce["pearson_r"]:.3f} (p={ce["pearson_p"]:.2e}), Spearman ρ={ce["spearman_rho"]:.3f}')
    ax3.set_xlabel('训练集日周期自相关系数 (lag=24h)')
    ax3.set_ylabel('学到的通道平均时域权重 α_c')

    fig.suptitle('图3：门控权重热力图及与信号周期物理属性的相关性验证', fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / 'fig03_gate_heatmaps_and_physics.png', bbox_inches='tight')
    plt.close(fig)


def fig04_gate_granularity_pareto(fig_dir: Path):
    pareto = read_json(ROOT / 'results' / 'diagnostics_extended' / 'gate_granularity_physics.json')['pareto']
    w_dyn = read_json(ROOT / 'results' / '改进门控' / 'Weather_s2023' / 'summary.json')

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    panels = [('Weather_H96', 'Weather (C=21, H=96)'), ('ETTh1_H96', 'ETTh1 (C=7, H=96)'),
              ('ETTh2_H96', 'ETTh2 (C=7, H=96)'), ('ECL_H96', 'ECL (C=321, H=96)')]
    ann_off = {
        'fixed': (4, 5), 'global': (5, -10), 'channel': (-46, 7),
        'additive_Q4': (-4, 10), 'ramp': (10, -14), 'table_Q4': (6, 8), 'table_Q96': (-44, 8),
    }

    for ax, (key, title) in zip(axes.flatten(), panels):
        if key not in pareto:
            continue
        pd_dict = pareto[key]
        pts = [(max(0.5, v['dof']), v['test_mse'], k) for k, v in pd_dict.items()]
        pts.sort(key=lambda x: x[0])

        # Plot all points
        for dof, mse, name in pts:
            if name.startswith('quarter_'):
                col, mk = '#457b9d', '^'
            elif name.startswith('additive_'):
                col, mk = '#2a9d8f', 'D'
            elif name.startswith('table_'):
                col, mk = '#d62828', 'o'
            elif name == 'ramp':
                col, mk = '#f4a261', 'P'
            elif name in ('fixed', 'global', 'channel'):
                col, mk = '#264653', 's'
            else:
                col, mk = '#6c757d', 'o'
            ax.scatter(dof, mse, color=col, marker=mk, s=55, zorder=4)
            if name in ann_off:
                ax.annotate(name, (dof, mse), fontsize=7.5, xytext=ann_off[name], textcoords='offset points')

        # Pareto front
        front_x, front_y = [], []
        best_so_far = float('inf')
        for dof, mse, _ in pts:
            if mse < best_so_far:
                best_so_far = mse
                front_x.append(dof)
                front_y.append(mse)
        ax.plot(front_x, front_y, color='#d62828', lw=1.6, ls='--', alpha=0.8, label='静态门控 Pareto 前沿')

        if key == 'Weather_H96':
            for fk, lbl in [('drift', '+漂移'), ('peak', '+谱峰'), ('both', '+双特征'), ('permuted', '+置乱对照')]:
                ax.scatter(w_dyn['parameter_count'][fk], w_dyn['test'][fk]['mse'],
                           color='#8e44ad', marker='*', s=95, zorder=5)
            ax.annotate('动态门控(+drift/peak/both)', (26, w_dyn['test']['both']['mse']),
                        fontsize=7.8, color='#8e44ad', xytext=(12, 16), textcoords='offset points',
                        arrowprops=dict(arrowstyle='->', color='#8e44ad', lw=0.8))

        ax.set_xscale('log')
        ax.margins(x=0.14, y=0.14)
        ax.set_xlabel('门控自由度 DoF（对数坐标，0→0.5标注）')
        ax.set_ylabel('冻结骨干测试 MSE')
        ax.set_title(title)
        ax.legend(loc='upper right', fontsize=8)

    fig.suptitle('图4：门控参数量-精度 Pareto 前沿扫描（从全局标量到通道×时间全表及动态特征对照）', fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_dir / 'fig04_gate_granularity_pareto.png', bbox_inches='tight')
    plt.close(fig)


def fig05_five_routes_comparison(fig_dir: Path):
    b_main = read_json(ROOT / 'results' / 'multi_horizon_benchmark' / 'leaderboard.json')['datasets']
    ps_agg = read_json(ROOT / 'results' / 'psloss_ablation' / 'aggregate.json')
    ta_agg = read_json(ROOT / 'results' / 'timealign_ablation' / 'aggregate.json')
    sr_agg = read_json(ROOT / 'results' / 'spectral_routing_trainable' / 'aggregate.json')
    aff_agg = read_json(ROOT / 'results' / '仿射归一化' / 'aggregate.json')

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    datasets = ['Weather', 'ETTh1', 'ETTh2']
    for ax, ds in zip(axes, datasets):
        hs = [96, 192, 336]
        routes = [
            ('1.静态门控(4×C)', []),
            ('2.联合门控微调', []),
            ('3.可训练频谱路由(E2E Soft)', []),
            ('4.PSLoss+GDW(单骨干)', []),
            ('5.PSLoss+联合门控', []),
            ('6.TimeAlign(单骨干)', []),
            ('7.TimeAlign+联合门控', []),
        ]
        for h in hs:
            base = b_main[ds]['horizons'][str(h)]['methods']['MixLinear_Fixed']['mse_mean']
            frz = b_main[ds]['horizons'][str(h)]['methods']['MixLinear_FrozenTable']['mse_mean']
            jnt = b_main[ds]['horizons'][str(h)]['methods']['MixLinear_JointTable']['mse_mean']
            routes[0][1].append(100.0 * (frz - base) / base)
            routes[1][1].append(100.0 * (jnt - base) / base)

            sr_k = f'{ds}_H{h}'
            if sr_k in sr_agg and 'e2e_soft_peak' in sr_agg[sr_k]:
                sr_base = sr_agg[sr_k]['unrouted_frozen']['test_mse_mean']
                # Compare against same cell unrouted fixed or multi-horizon base
                routes[2][1].append(100.0 * (sr_agg[sr_k]['e2e_soft_peak']['test_mse_mean'] - base) / base)
            else:
                routes[2][1].append(np.nan)

            ps_k = f'{ds}_H{h}'
            ps_base = ps_agg[ps_k]['mse_only']['test_mse_mean']
            routes[3][1].append(100.0 * (ps_agg[ps_k]['gdw_psloss']['test_mse_mean'] - ps_base) / ps_base)
            routes[4][1].append(100.0 * (ps_agg[ps_k]['gdw_psloss_joint_gate']['test_mse_mean'] - ps_base) / ps_base)

            ta_base = ta_agg[ps_k]['base_mse']['test_mse_mean']
            routes[5][1].append(100.0 * (ta_agg[ps_k]['timealign_full']['test_mse_mean'] - ta_base) / ta_base)
            routes[6][1].append(100.0 * (ta_agg[ps_k]['timealign_full_joint_gate']['test_mse_mean'] - ta_base) / ta_base)

        x = np.arange(len(routes))
        w = 0.25
        h_cols = ['#264653', '#2a9d8f', '#e76f51']
        for j, h in enumerate(hs):
            vals = [r[1][j] for r in routes]
            ax.bar(x + (j - 1) * w, vals, width=w, color=h_cols[j], label=f'H={h}')
        if ds == 'Weather':
            aff_delta = 100.0 * (aff_agg['short']['Weather']['test']['selected']['mse']['mean'] - 0.181295) / 0.181295
            ax.axhline(aff_delta, color='#9b2226', ls=':', lw=1.4, label=f'联合门+仿射RevIN(H=96: {aff_delta:.1f}%)')
            ax.set_ylim(-13.2, 5.0)
        ax.axhline(0.0, color='black', lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([r[0] for r in routes], rotation=28, ha='right', fontsize=8)
        ax.set_ylabel('相对原版 MixLinear MSE 变化 (%)  [负值=改善]')
        ax.set_title(f'{ds}：五大文献改进路线横向对比')
        if ds == 'Weather':
            ax.legend(fontsize=7.3, loc='upper left', ncol=2)
        else:
            ax.legend(fontsize=7.5)

    fig.suptitle('图5：课程项目五大文献改进路线（门控/RevIN/频谱路由/PSLoss/TimeAlign）相对原版 MSE 变化率', fontsize=12.8, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / 'fig05_five_routes_comparison.png', bbox_inches='tight')
    plt.close(fig)


def fig06_psloss_timealign_ablation(fig_dir: Path):
    ps_agg = read_json(ROOT / 'results' / 'psloss_ablation' / 'aggregate.json')
    ta_agg = read_json(ROOT / 'results' / 'timealign_ablation' / 'aggregate.json')

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    # Panel 1: PSLoss leave-one-out on H=192 across ETTh1, ETTh2, Weather
    ax1 = axes[0]
    ps_keys = ['mse_only', 'fixed_psloss', 'gdw_psloss', 'no_corr', 'no_fluct', 'no_mean', 'gdw_psloss_joint_gate']
    ps_lbls = ['纯MSE', '固定权重PS', 'GDW完整PS', '去相关性*', '去波动KL*', '去均值项*', 'GDW+联合门']
    ds_list = ['ETTh1', 'ETTh2', 'Weather']
    x = np.arange(len(ps_keys))
    w = 0.26
    for i, ds in enumerate(ds_list):
        d = ps_agg[f'{ds}_H192']
        base_3 = d['mse_only']['test_mse_mean']
        s23_p = ROOT / 'results' / 'psloss_ablation' / f'{ds}_H192_s2023' / 'summary.json'
        base_s23 = read_json(s23_p)['results']['mse_only']['test']['mse'] if s23_p.is_file() else base_3
        rels = []
        for k in ps_keys:
            b_ref = base_s23 if k in ('no_corr', 'no_fluct', 'no_mean') else base_3
            rels.append(100.0 * (d[k]['test_mse_mean'] - b_ref) / b_ref)
        ax1.bar(x + (i - 1) * w, rels, width=w, label=ds)
    ax1.axhline(0.0, color='black', lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ps_lbls, rotation=28, ha='right', fontsize=8)
    ax1.set_ylabel('相对同种子纯MSE的测试MSE变化 (%)')
    ax1.set_title('PSLoss 梯度平衡与子损失消融 (H=192, *为s2023对照)')
    ax1.legend()

    # Panel 2: Patch Pearson correlation gain (MSE vs GDW vs GDW+Gate) across H={96,192,336}
    ax2 = axes[1]
    groups = [f'{ds}\nH{h}' for ds in ('ETTh1', 'ETTh2', 'Weather') for h in (96, 192, 336)]
    c_mse = [ps_agg[f'{ds}_H{h}']['mse_only']['patch_corr_mean'] for ds in ('ETTh1', 'ETTh2', 'Weather') for h in (96, 192, 336)]
    c_gdw = [ps_agg[f'{ds}_H{h}']['gdw_psloss']['patch_corr_mean'] for ds in ('ETTh1', 'ETTh2', 'Weather') for h in (96, 192, 336)]
    c_jnt = [ps_agg[f'{ds}_H{h}']['gdw_psloss_joint_gate']['patch_corr_mean'] for ds in ('ETTh1', 'ETTh2', 'Weather') for h in (96, 192, 336)]
    xg = np.arange(len(groups))
    ax2.plot(xg, c_mse, 'o--', color='#6c757d', label='纯MSE')
    ax2.plot(xg, c_gdw, 's-', color='#2a9d8f', label='PSLoss+GDW')
    ax2.plot(xg, c_jnt, 'D-', color='#d62828', label='PSLoss+联合门')
    ax2.set_xticks(xg)
    ax2.set_xticklabels(groups, fontsize=7.5)
    ax2.set_ylabel('测试集段内 Pearson 相关系数')
    ax2.set_title('PSLoss 对预测局部波形结构相关性的提升')
    ax2.legend()

    # Panel 3: TimeAlign ablation
    ax3 = axes[2]
    ta_keys = ['base_mse', 'rec_local', 'timealign_full', 'timealign_full_joint_gate']
    ta_lbls = ['纯MSE基线', '重构+局部对齐', '重构+全局+局部', 'TimeAlign+联合门']
    xt = np.arange(len(ta_keys))
    for i, ds in enumerate(ds_list):
        vals = []
        for k in ta_keys:
            rels_h = [
                100.0 * (ta_agg[f'{ds}_H{h}'][k]['test_mse_mean'] - ta_agg[f'{ds}_H{h}']['base_mse']['test_mse_mean'])
                / ta_agg[f'{ds}_H{h}']['base_mse']['test_mse_mean']
                for h in (96, 192, 336)
            ]
            vals.append(np.mean(rels_h))
        ax3.bar(xt + (i - 1) * w, vals, width=w, label=ds)
    ax3.axhline(0.0, color='black', lw=0.8)
    ax3.set_xticks(xt)
    ax3.set_xticklabels(ta_lbls, rotation=24, ha='right', fontsize=8)
    ax3.set_ylabel('H={96,192,336} 平均 MSE 变化 (%)')
    ax3.set_title('TimeAlign 未来重构与特征对齐消融')
    ax3.legend()

    fig.suptitle('图6：PSLoss 结构损失消融（左/中）与 TimeAlign 未来信息对齐消融（右）', fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / 'fig06_psloss_timealign_ablation.png', bbox_inches='tight')
    plt.close(fig)


def fig07_spectral_routing_frozen_vs_e2e(fig_dir: Path):
    sr = read_json(ROOT / 'results' / 'spectral_routing_trainable' / 'aggregate.json')
    keys = [
        ('unrouted_frozen', '不分流(冻结门)'),
        ('unrouted_joint', '不分流(联合微调)'),
        ('frozen_hard_low', '冻结硬低通'),
        ('frozen_hard_peak', '冻结硬Top-K'),
        ('frozen_soft_low', '冻结软残差低通'),
        ('frozen_soft_peak', '冻结软残差Top-K'),
        ('e2e_hard_low', '端到端硬低通'),
        ('e2e_hard_peak', '端到端硬Top-K'),
        ('e2e_soft_peak', '端到端软路由Top-K'),
    ]
    panels = ['ETTh1_H96', 'ETTh2_H96', 'Weather_H96', 'ETTh1_H192', 'ETTh2_H192', 'Weather_H192']
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.8))
    bar_cols = ['#264653', '#d62828', '#adb5bd', '#6c757d', '#4ea8de', '#2a9d8f', '#f4a261', '#e76f51', '#8e44ad']

    for ax, pk in zip(axes.flatten(), panels):
        if pk not in sr:
            ax.set_visible(False)
            continue
        d = sr[pk]
        x = np.arange(len(keys))
        vals = [d[k]['test_mse_mean'] for k, _ in keys]
        bars = ax.bar(x, vals, color=bar_cols, width=0.68)
        for i, (k, _) in enumerate(keys):
            if 'soft' in k:
                g = d[k]['mean_gamma']
                ax.text(i, vals[i], f'γ={g:.2f}', ha='center', va='bottom', fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in keys], rotation=32, ha='right', fontsize=7.8)
        ax.set_ylabel('测试 MSE')
        ax.set_title(f'{pk.replace("_", " ")} (n={d["unrouted_frozen"]["n_seeds"]}种子)')
        ymin = min(vals) * 0.94
        ymax = max(vals) * 1.04
        ax.set_ylim(ymin, ymax)

    fig.suptitle('图7：频谱路由消融——冻结硬分流退化原因验证 vs 零初始化软残差与端到端联合训练', fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_dir / 'fig07_spectral_routing_frozen_vs_e2e.png', bbox_inches='tight')
    plt.close(fig)


def fig08_protocol_and_alpha_sweep(fig_dir: Path):
    b_main = read_json(ROOT / 'results' / 'multi_horizon_benchmark' / 'leaderboard.json')['datasets']
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2))

    # Panel 1: Official L=720 Reproduction vs 7:1:2 L=336 (ETTh1 & ETTh2)
    ax1 = axes[0]
    hs_off = [96, 192, 336, 720]
    hs_cmp = [96, 192, 336]
    e1_off = [read_json(ROOT / 'results' / f'official_ETTh1_{h}_s2023' / 'summary.json')['test']['mse'] for h in hs_off]
    e2_off = [read_json(ROOT / 'results' / f'official_ETTh2_{h}_s2023' / 'summary.json')['test']['mse'] for h in hs_off]
    e1_jnt = [b_main['ETTh1']['horizons'][str(h)]['methods']['MixLinear_JointTable']['mse_mean'] for h in hs_cmp]
    e2_jnt = [b_main['ETTh2']['horizons'][str(h)]['methods']['MixLinear_JointTable']['mse_mean'] for h in hs_cmp]
    ax1.plot(hs_off, e1_off, 'o-', color='#264653', lw=2.0, label='ETTh1 官方划分 L=720 (原版)')
    ax1.plot(hs_cmp, e1_jnt, 's--', color='#d62828', lw=2.0, label='ETTh1 7:1:2 L=336 (联合门)')
    ax1.plot(hs_off, e2_off, 'o-', color='#2a9d8f', lw=2.0, label='ETTh2 官方划分 L=720 (原版)')
    ax1.plot(hs_cmp, e2_jnt, 's--', color='#f4a261', lw=2.0, label='ETTh2 7:1:2 L=336 (联合门)')
    ax1.set_xticks(hs_off)
    ax1.set_xlabel('预测步长 H')
    ax1.set_ylabel('测试 MSE')
    ax1.set_title('官方划分 (L=720) 复现 vs 7:1:2 (L=336)')
    ax1.legend(fontsize=7.8)

    # Panel 2: Border Protocol Comparison on H=96, L=336, s2023
    ax2 = axes[1]
    groups = ['ETTh1\n官方边界(1年)', 'ETTh1\n7:1:2划分(2年)', 'Weather\n7:1:2划分']
    dl_vals = [
        read_json(ROOT / 'results' / 'borders_ETTh1_DLinear_96_s2023' / 'summary.json')['test']['mse'],
        read_json(ROOT / 'results' / 'full_ETTh1_DLinear_96_s2023' / 'summary.json')['test']['mse'],
        read_json(ROOT / 'results' / 'full_Weather_DLinear_96_s2023' / 'summary.json')['test']['mse'],
    ]
    mx_vals = [
        read_json(ROOT / 'results' / 'borders_ETTh1_MixLinear_96_s2023' / 'summary.json')['test']['mse'],
        read_json(ROOT / 'results' / 'full_ETTh1_MixLinear_96_s2023' / 'summary.json')['test']['mse'],
        read_json(ROOT / 'results' / 'full_Weather_MixLinear_96_s2023' / 'summary.json')['test']['mse'],
    ]
    jt_vals = [
        np.nan,
        b_main['ETTh1']['horizons']['96']['methods']['MixLinear_JointTable']['mse_mean'],
        b_main['Weather']['horizons']['96']['methods']['MixLinear_JointTable']['mse_mean'],
    ]
    xb = np.arange(len(groups))
    w = 0.26
    ax2.bar(xb - w, dl_vals, width=w, color='#e76f51', label='DLinear')
    ax2.bar(xb, mx_vals, width=w, color='#264653', label='MixLinear(原固定α)')
    ax2.bar(xb[1:] + w, jt_vals[1:], width=w, color='#d62828', label='MixLinear+联合门(3种子均值)')
    for i, v in enumerate(dl_vals):
        ax2.text(xb[i] - w, v + 0.006, f'{v:.3f}', ha='center', fontsize=7.5)
    for i, v in enumerate(mx_vals):
        ax2.text(xb[i], v + 0.006, f'{v:.3f}', ha='center', fontsize=7.5)
    for i in (1, 2):
        ax2.text(xb[i] + w, jt_vals[i] + 0.006, f'{jt_vals[i]:.3f}', ha='center', fontsize=7.5)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(groups, fontsize=8.5)
    ax2.set_ylim(0.0, 0.56)
    ax2.set_ylabel('测试 MSE (H=96, L=336)')
    ax2.set_title('切分边界差异对模型强弱排序的影响')
    ax2.legend(fontsize=7.8, loc='upper right')

    # Panel 3: Fixed Scalar Alpha Sweep vs Joint Table Gate
    ax3 = axes[2]
    alphas_str = ['0.00', '0.25', '0.50', '0.75', '0.95', '1.00']
    alphas = [float(a) for a in alphas_str]
    w_sweep = [read_json(ROOT / 'results' / f'sweep_Weather_alpha{a}_H96_L336_s2023' / 'summary.json')['test']['mse'] for a in alphas_str]
    e_sweep = [read_json(ROOT / 'results' / f'sweep_ETTh1_alpha{a}_H96_L336_s2023' / 'summary.json')['test']['mse'] for a in alphas_str]

    ax3_r = ax3.twinx()
    l1, = ax3.plot(alphas, w_sweep, 'o-', color='#264653', lw=2.0, label='Weather 固定标量 α (左轴)')
    l2 = ax3.axhline(b_main['Weather']['horizons']['96']['methods']['MixLinear_JointTable']['mse_mean'],
                     color='#2a9d8f', ls='--', lw=1.8, label='Weather 联合门控 (左轴)')
    l3, = ax3_r.plot(alphas, e_sweep, 's-', color='#e76f51', lw=2.0, label='ETTh1 固定标量 α (右轴)')
    l4 = ax3_r.axhline(b_main['ETTh1']['horizons']['96']['methods']['MixLinear_JointTable']['mse_mean'],
                       color='#d62828', ls='--', lw=1.8, label='ETTh1 联合门控 (右轴)')
    ax3.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax3.set_ylim(0.155, 0.265)
    ax3_r.set_ylim(0.420, 0.468)
    ax3.set_xlabel('全局固定混合权重 α (0=纯频域, 1=纯时域)')
    ax3.set_ylabel('Weather 测试 MSE', color='#264653')
    ax3_r.set_ylabel('ETTh1 测试 MSE', color='#e76f51')
    ax3_r.spines['top'].set_visible(False)
    ax3.set_title('全局标量 α 扫描 vs 通道-时段联合门控 (H=96)')
    lines = [l1, l2, l3, l4]
    ax3.legend(lines, [ln.get_label() for ln in lines], fontsize=7.4, loc='upper right')

    fig.suptitle('图8：官方划分复现、边界协议差异对照与全局固定标量 α 扫描（联合门控显著超越任意全局 α）', fontsize=12.8, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / 'fig08_protocol_and_alpha_sweep.png', bbox_inches='tight')
    plt.close(fig)


def fig09_weather_anomaly_hygiene(fig_dir: Path):
    hyg = read_json(ROOT / 'results' / 'diagnostics_extended' / 'weather_anomaly_hygiene.json')
    vers = hyg['versions']
    models = ['DLinear', 'MixLinear_Fixed', 'MixLinear_JointTable']
    m_lbls = ['DLinear', 'MixLinear(固定α)', 'MixLinear+联合门']

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))
    ax1 = axes[0]
    x = np.arange(len(models))
    w = 0.2
    specs = [
        ('raw_with_minus9999', 'all_mse_mean', '原始数据(全测试集)', '#6c757d'),
        ('causal_imputed', 'all_mse_mean', '因果填补(全测试集)', '#e76f51'),
        ('raw_with_minus9999', 'clean_mse_mean', '原始数据(干净目标掩码)', '#457b9d'),
        ('causal_imputed', 'clean_mse_mean', '因果填补(干净目标掩码)', '#2a9d8f'),
    ]
    for i, (vn, mk, lbl, col) in enumerate(specs):
        ys = [vers[vn][m][mk] for m in models]
        ax1.bar(x + (i - 1.5) * w, ys, width=w, color=col, label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_lbls)
    ax1.set_ylabel('3种子测试 MSE (Weather, H=96)')
    ax1.set_title(f'整体测试 MSE（干净目标窗口 {hyg["test_windows_clean_target"]}/{hyg["test_windows_total"]}）')
    ax1.legend(fontsize=8)

    ax2 = axes[1]
    ch_names = list(hyg['anomaly_counts'].keys())
    xc = np.arange(len(ch_names))
    w2 = 0.18
    for i, (vn, lbl, col) in enumerate([
        ('raw_with_minus9999', '原始数据(DLinear)', '#adb5bd'),
        ('causal_imputed', '因果填补(DLinear)', '#e76f51'),
        ('raw_with_minus9999', '原始数据(Mix+联合门)', '#457b9d'),
        ('causal_imputed', '因果填补(Mix+联合门)', '#2a9d8f'),
    ]):
        mod = 'DLinear' if 'DLinear' in lbl else 'MixLinear_JointTable'
        ys = [vers[vn][mod]['affected_channels'][ch]['clean_mse'] for ch in ch_names]
        ax2.bar(xc + (i - 1.5) * w2, ys, width=w2, color=col, label=lbl)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([f'{c}\n(异常{hyg["anomaly_counts"][c]["total"]}行)' for c in ch_names], fontsize=8.5)
    ax2.set_ylabel('异常通道干净目标 MSE')
    ax2.set_title('受 -9999 传感器故障影响的三个具体通道前后对比')
    ax2.legend(fontsize=8)

    fig.suptitle('图9：Weather 数据集 -9999 传感器异常值因果治理实验（严格无未来信息前向填补）', fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / 'fig09_weather_anomaly_hygiene.png', bbox_inches='tight')
    plt.close(fig)


def fig10_hyperparam_period_lpf_heatmap(fig_dir: Path):
    grid = read_json(ROOT / 'results' / 'diagnostics_extended' / 'period_lpf_grid.json')
    ps = ['4', '8', '12', '24']
    lpfs = ['1', '2', '4', '7']
    datasets = ['ETTh1', 'ETTh2', 'Weather']

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2))
    for col, ds in enumerate(datasets):
        mat_fx = np.array([[grid[ds][p][l]['fixed_mse'] for l in lpfs] for p in ps])
        mat_jt = np.array([[grid[ds][p][l]['joint_mse'] for l in lpfs] for p in ps])
        vmin = min(mat_fx.min(), mat_jt.min())
        vmax = max(mat_fx.max(), mat_jt.max())

        for row, (mat, tag) in enumerate([(mat_fx, '固定 α=0.25'), (mat_jt, '联合门控微调')]):
            ax = axes[row, col]
            im = ax.imshow(mat, cmap='YlGnBu', vmin=vmin, vmax=vmax)
            ax.set_xticks(range(len(lpfs)))
            ax.set_xticklabels([f'lpf={l}' for l in lpfs])
            ax.set_yticks(range(len(ps)))
            ax.set_yticklabels([f'P={p}' for p in ps])
            ax.set_title(f'{ds} | {tag}\n范围 [{mat.min():.4f}, {mat.max():.4f}], std={mat.std():.4f}')
            for i in range(len(ps)):
                for j in range(len(lpfs)):
                    val = mat[i, j]
                    ax.text(j, i, f'{val:.4f}', ha='center', va='center', fontsize=8,
                            color='white' if val > (vmin + 0.55 * (vmax - vmin)) else 'black')
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle('图10：周期切片长度 period_len × 截断频率 lpf 二维超参敏感性热力图（联合门控显著降低超参敏感度）', fontsize=12.8, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_dir / 'fig10_hyperparam_period_lpf_heatmap.png', bbox_inches='tight')
    plt.close(fig)


def fig11_qualitative_and_efficiency(fig_dir: Path, out_name: str = 'fig09_qualitative_and_efficiency.png', fig_num: str = '图9'):
    bench = read_json(ROOT / 'results' / 'diagnostics_extended' / 'cpu_benchmark.json')
    b_main = read_json(ROOT / 'results' / 'multi_horizon_benchmark' / 'leaderboard.json')['datasets']

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2))

    # Panel 1 & 2: Real qualitative forecast curves on Weather (T degC) and ETTh1 (OT)
    for ax, ds, ch_name, win_idx in [
        (axes[0], 'Weather', 'T (degC)', 1000),
        (axes[1], 'ETTh1', 'OT', 1200),
    ]:
        sp = DATASET_SPECS[ds]
        L, H = 336, 96
        (_, _, test), _, cols, _ = load_windows_ext(ds, L, H, 'comparison')
        ch = cols.index(ch_name)
        cell_dir = ROOT / 'results' / 'multi_horizon_benchmark' / 'cells' / f'{ds}_H96_s2023'
        bb_dir = ROOT / 'results' / ('sweep_' + ds + '_alpha0.25_H96_L336_s2023')
        bb = build_mixlinear(L, H, len(cols), sp['period'], sp['alpha'], sp['lpf']).eval()
        bb.load_state_dict(torch.load(bb_dir / 'best.pt', map_location='cpu', weights_only=True))
        jm = GatedPredictor(build_mixlinear(L, H, len(cols), sp['period'], sp['alpha'], sp['lpf']),
                            FusionGate('table', len(cols), sp['alpha']), freeze_backbone=True).eval()
        jm.load_state_dict(torch.load(cell_dir / 'joint_table.pt', map_location='cpu', weights_only=True))

        idx = min(win_idx, len(test) - 1)
        xy = test[idx:idx + 1]
        x_in = xy[:, :L].contiguous()
        y_true = xy[0, L:, ch].numpy()
        with torch.no_grad():
            y_fx = bb(x_in)[0, :, ch].numpy()
            y_jt = jm(x_in)[0, :, ch].numpy()
            t_b, f_b = branch_outputs(jm.backbone, x_in)
            t_c = t_b[0, :, ch].numpy()
            f_c = f_b[0, :, ch].numpy()
        hist = x_in[0, -48:, ch].numpy()
        ax.plot(np.arange(-48, 0), hist, color='#adb5bd', lw=1.3, label='历史末尾48步')
        steps = np.arange(0, H)
        ax.plot(steps, y_true, color='black', lw=2.0, label='真实未来')
        ax.plot(steps, y_fx, '--', color='#264653', lw=1.6, label='MixLinear(原固定α)')
        ax.plot(steps, y_jt, '-', color='#d62828', lw=2.0, label='MixLinear+联合门控')
        ax.plot(steps, t_c, ':', color='#e76f51', lw=1.1, alpha=0.8, label='时域分支 T')
        ax.plot(steps, f_c, '-.', color='#2a9d8f', lw=1.1, alpha=0.8, label='频域分支 F')
        ax.axvline(0, color='gray', ls=':', lw=1.0)
        ax.set_title(f'{ds} [{ch_name}] 真实测试样本波形与双支分解')
        ax.set_xlabel('相对预测起点步数')
        ax.set_ylabel('标准化数值')
        ax.legend(fontsize=7.2, ncol=2)

    # Panel 3: Efficiency Pareto (Weather H=96): weight_bytes vs batch=1 latency vs Test MSE
    ax3 = axes[2]
    w_b = bench['Weather']
    w_mse = b_main['Weather']['horizons']['96']['methods']
    pts = [
        ('NLinear', 'NLinear', '#6c757d', 's', (-42, 10)),
        ('RLinear', 'RLinear', '#457b9d', 's', (-44, -14)),
        ('DLinear', 'DLinear', '#e76f51', '^', (-38, 12)),
        ('FITSLinear', 'FITSLinear', '#8e44ad', 'D', (8, 8)),
        ('MixLinear_Fixed', 'MixLinear_Fixed', '#264653', 'o', (22, -26)),
        ('MixLinear_FrozenCompact', 'MixLinear_FrozenCompact', '#52b788', 'o', (10, 14)),
        ('MixLinear_FrozenTable', 'MixLinear_FrozenTable', '#2a9d8f', 'o', (18, 0)),
        ('MixLinear_Ramp', 'MixLinear_Ramp', '#f4a261', 'P', (-18, -36)),
    ]
    for bk, mk, col, shape, offset in pts:
        if bk not in w_b or mk not in w_mse:
            continue
        xb = max(1, w_b[bk]['weight_bytes'])
        yb = w_b[bk]['batch_1']['p50_us']
        mse_v = w_mse[mk]['mse_mean']
        ax3.scatter(xb, yb, color=col, marker=shape, s=80, zorder=4)
        ax3.annotate(f'{mk.replace("MixLinear_", "Mix-")}\n({mse_v:.4f})', (xb, yb),
                     fontsize=7.2, xytext=offset, textcoords='offset points',
                     arrowprops=dict(arrowstyle='-', color='#adb5bd', lw=0.6))
    ax3.set_xscale('log')
    ax3.set_xlim(450, 500000)
    ax3.set_ylim(20, 920)
    ax3.set_xlabel('模型参数字节数 (log scale, bytes)')
    ax3.set_ylabel('CPU batch=1 推理延迟 p50 (μs)')
    ax3.set_title('Weather (H=96)：参数体量 vs 推理延迟 vs MSE')

    fig.suptitle(f'{fig_num}：典型样本时频双分支预测波形分解与轻量化模型计算效率对比', fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / out_name, bbox_inches='tight')
    plt.close(fig)


def main():
    warnings.filterwarnings('ignore', message='Complex modules are a new feature')
    setup_fonts()
    fig_dir = ROOT / 'results' / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    has_hyg = (ROOT / 'results' / 'diagnostics_extended' / 'weather_anomaly_hygiene.json').is_file()
    has_grid = (ROOT / 'results' / 'diagnostics_extended' / 'period_lpf_grid.json').is_file()

    generators = [
        ('fig01', lambda fd: fig01_7datasets_multi_horizon(fd)),
        ('fig02', lambda fd: fig02_attribution_ablation_ci(fd)),
        ('fig03', lambda fd: fig03_gate_heatmaps_and_physics(fd)),
        ('fig04', lambda fd: fig04_gate_granularity_pareto(fd)),
        ('fig05', lambda fd: fig05_five_routes_comparison(fd)),
        ('fig06', lambda fd: fig06_psloss_timealign_ablation(fd)),
        ('fig07', lambda fd: fig07_spectral_routing_frozen_vs_e2e(fd)),
        ('fig08', lambda fd: fig08_protocol_and_alpha_sweep(fd)),
    ]
    if has_hyg:
        generators.append(('fig09_hyg', fig09_weather_anomaly_hygiene))
    if has_grid:
        generators.append(('fig10_grid', fig10_hyperparam_period_lpf_heatmap))
    if has_hyg and has_grid:
        generators.append(('fig11', lambda fd: fig11_qualitative_and_efficiency(fd, 'fig11_qualitative_and_efficiency.png', '图11')))
    else:
        generators.append(('fig09', lambda fd: fig11_qualitative_and_efficiency(fd, 'fig09_qualitative_and_efficiency.png', '图9')))

    for tag, fn in generators:
        try:
            fn(fig_dir)
            print(f'[Generated] {tag}', flush=True)
        except Exception as exc:
            print(f'[FAILED] {tag}: {exc}', flush=True)
            raise


if __name__ == '__main__':
    main()
