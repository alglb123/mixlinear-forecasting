# MixLinear 多变量时间序列预测实验

人工智能课程项目：复现 MixLinear，并检验根据变量和预测距离学习时域/频域融合比例，能否改善预测。保留实验配置、训练日志、权重与结果，原始数据不随仓库分发。

**首次阅读：** [项目全流程总结：研究设想、实验与结论](项目全流程总结.md)。

## 核心结果

输入 336 步、预测 96 步，测试 MSE 越低越好。每行内部使用相同的时间切分。不同数据集的 MSE 不能直接比较。

|数据集|种子|固定 α|冻结骨干，只学门控|骨干与门控联合微调|
|---|---|---:|---:|---:|
|Weather|2023–2025 均值|0.181295|0.168662|0.160823|
|ETTh1|2023–2025 均值|0.442569|0.431219|0.424321|
|ECL|2023 单次|0.171513|0.169653|0.169118|

ECL 的联合微调相对本地原版下降约 1.40%，但仍落后于同长度外部报告的 MixLinear（0.147）和 GatedLinear（0.129）。这是小幅迁移收益，不是 SOTA。

## 复查与运行

- [基线复现与训练记录](results/训练索引.md)；[数据下载脚本](experiments/download_datasets.py)
- [门控与联合微调](results/改进门控/)；[仿射归一化消融](results/仿射归一化/)
- [ECL 下载和对照口径](results/ECL/对照口径.md)；[ECL 实测结果](results/ECL/H96_s2023/comparison.json)
- [频谱路由消融](results/MixLinear频谱路由/课堂说明.md)

环境需 Python、PyTorch、NumPy。从项目根目录运行，下载的数据放入 `data/`。归档目录不覆盖，复跑请指定新输出目录，例如：

```sh
python experiments/run_ecl.py --horizon 96 --seed 2023 --out rerun/ECL
```

上游模型源码保留在 `upstream/`，实验运行记录见 `results/`。


---

## 补充课程汇报实验与交付物索引

在严格保持 `upstream/` 与上述全部已有归档结果目录只读不变的前提下，本项目补充了面向课程汇报的系统化零泄露实验体系（新增脚本位于 [`experiments/`](experiments/)，完整技术分析与 15 页 PPT 大纲见报告文档）：

- **[完整技术报告与 PPT 大纲](课程汇报完整实验报告.md)**；需要 Word 版时运行 `python experiments/export_docx_report.py`。
- **高清可视化图表（300 DPI，共 9 张）**：[`results/figures/`](results/figures/)
  - `fig01_7datasets_multi_horizon.png`：7 大数据集 × 4 步长（48/96/192/336）× 13 方法对比总览
  - `fig02_attribution_ablation_ci.png`：9 组等预算归因消融与 1 周时间块 Bootstrap 95% 置信区间
  - `fig03_gate_heatmaps_and_physics.png`：Weather 门控权重热力图及通道周期物理属性相关性检验
  - `fig04_gate_granularity_pareto.png`：门控自由度（$0\text{–}96C$）Pareto 前沿与动态特征对照
  - `fig05_five_routes_comparison.png`：门控、仿射 RevIN、可训练频谱路由、PSLoss、TimeAlign 横向对比
  - `fig06_psloss_timealign_ablation.png`：PSLoss 梯度动态加权（GDW）及 TimeAlign 未来信息对齐消融
  - `fig07_spectral_routing_frozen_vs_e2e.png`：冻结硬分流退化机制验证 vs 软残差与端到端软路由
  - `fig08_protocol_and_alpha_sweep.png`：官方 $L=720$ 复现、切分边界对照及全局标量 $\alpha$ 扫描
  - `fig09_qualitative_and_efficiency.png`：典型样本双支波形分解与 CPU 参数量/推理延迟权衡
- **补充实验原始结果目录**：
  - [`results/attribution_ablation/`](results/attribution_ablation/aggregate.json)：9 组严格等预算归因与块 Bootstrap CI（Weather / ETTh1 / ETTh2）
  - [`results/multi_horizon_benchmark/`](results/multi_horizon_benchmark/leaderboard.json)：ETTh1 / ETTh2 / Weather × 4 步长 × 3 种子 × 13 方法榜单
  - [`results/extended_datasets/`](results/extended_datasets/leaderboard.json)：ETTm1 / ETTm2 / Exchange（3 种子）与 ECL（s2023，互质训练步长）4 步长榜单
  - [`results/psloss_ablation/`](results/psloss_ablation/aggregate.json) & [`results/timealign_ablation/`](results/timealign_ablation/aggregate.json)：PSLoss+GDW 与 TimeAlign 结构/对齐消融
  - [`results/spectral_routing_trainable/`](results/spectral_routing_trainable/aggregate.json)：可训练频谱路由消融（3 种子全覆盖）
  - [`results/diagnostics_extended/`](results/diagnostics_extended/)：门控粒度 Pareto 扫描、Weather/ECL 物理相关性（`gate_granularity_physics.json`）与单核 CPU 延迟基准（`cpu_benchmark.json`）
- **自动化验证测试**：`.venv/bin/python experiments/test_revin_affine.py -v`（保护归档只读完整性）与 `.venv/bin/pytest experiments/test_supplementary_suite.py -v`（校验零泄露、代数等价、7 数据集几何与全 JSON 数值完整性）
