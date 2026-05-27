# Drug Prophet — Industrial Fermentation Penicillin Concentration Prediction

**Mettler Toledo Industrial AI Challenge · 2026**

[English](#english) | [中文](#chinese)

---

<h2 id="english">English</h2>

## Overview

Drug Prophet is a machine learning solution for predicting the **final stable penicillin concentration** in industrial fed-batch fermentation from **early-window time-series observations only**. This project is a submission for the [Mettler Toledo Industrial AI Challenge](https://kaggle.com/competitions/mt-ai-innovation-challenge-drug-prophet) hosted on Kaggle.

The task is a **soft-sensor benchmark**: given only the early portion of a complex fermentation batch (5%-35% of the full batch duration), estimate the final product concentration accurately enough to support real operational decisions — such as early fault detection, feed strategy adjustment, and batch prioritization.

## Background

The benchmark is built on an industrial-scale penicillin fermentation simulator (IndPenSim) described by Goldrick et al. (2015). It models a **100,000 L fermenter** operated with *Penicillium chrysogenum*, capturing key process dynamics:

- Biomass growth and penicillin synthesis
- Oxygen transfer and dissolved gas behavior
- Viscosity change and pH control
- Nutrient limitation and substrate consumption
- Typical process disturbances

In a fed-batch process, feed streams, air, acid/base, and antifoam are adjusted continuously. Early observations contain predictive signal, but are noisy and incomplete — making this a challenging real-world regression problem.

## Dataset

| Property | Value |
|----------|-------|
| Training batches | 45 |
| Test batches | 45 (20 public + 25 private) |
| Sample-level features | 108 columns |
| Observation windows | 4 per batch (5%, 10%, 20%, 35%) |
| Target | `target_stable_mean` (final penicillin concentration) |
| Evaluation metric | Mean Absolute Error (MAE) |

### Features

- **7 metadata fields**: sample_id, batch_id, control_type, window_pct, step_idx, t_rel, control_type_id
- **37 process variables**: time, aeration rate, agitator RPM, sugar/acid/base feed rates, temperatures, pH, DO, OUR, CER, vessel volume, etc.
- **64 PCA Raman spectra components** (`spc_001` to `spc_064`): compressed from 2,400 raw spectral channels
- **control_type** (batch-level): `recipe` (recipe-driven), `operator` (manual control), `apc` (advanced process control)

### Key Challenges

- **Extremely small sample size**: 45 batches — everything must be conservative
- **Distribution shift**: public LB uses longer windows; private LB uses shorter windows with heavier noise and missingness
- **Control-type heterogeneity**: APC batches are consistently higher-yielding; recipe/operator batches have much higher variance
- **Data quality**: missing values, block-wise missing segments, value perturbation intentionally retained

## Project Architecture

```
drug-prophet/
├── orchestrator.py              # Main scheduler: sandbox + CV + leaderboard
├── config.py                    # Global configuration & LightGBM params
├── auto_evolve.py               # Genetic algorithm for autonomous feature subset selection
├── visualize.py                 # Charts: MAE trend, strategy comparison, fold distribution
├── strategies/                  # ~70 feature engineering strategies (each is a standalone .py)
│   ├── baseline_01_minimal.py   # Minimal baseline (~41 features)
│   ├── baseline_02_standard.py  # Standard baseline (~56 features)
│   ├── baseline_03_rich.py      # Rich feature baseline (~72 features)
│   ├── claude_v28_lean70.py     # 67-feature champion (standard CV: MAE 3.81)
│   ├── claude_v29_ultra_lean.py # 52-feature (stratified CV: MAE 4.06)
│   └── ...                      # 60+ iteration strategies
├── methodology/                 # Lessons learned & evaluation methodology
│   ├── 01_mae_reliability_criteria.md
│   ├── 03_strategy_catalog.md
│   └── ...
├── kaggle_upload/               # Competition data files
├── runs/                        # Experiment results, leaderboards, submissions
├── models/                      # Saved model files
└── notebooks/                   # EDA notebooks
```

## How It Works

### Orchestrator Pipeline

```
Discover strategies → Sandbox test → Stratified CV → Feature importance → Generate predictions → Ensemble
```

1. **Strategy Discovery**: Scans `strategies/` for `.py` files with an `extract_features()` function
2. **Sandbox Test**: Simulates private test conditions (20% batch truncation, 15% random noise) to verify robustness — feature count ≤ 80, NaN ratio < 15%, no Inf
3. **Stratified 5-Fold CV**: Sorts batches by target value, then round-robin assigns to folds ensuring each fold covers the full yield range. Trains LightGBM with conservative parameters
4. **Leaderboard**: Ranks strategies by CV MAE, tracks historical progress
5. **Ensemble**: Weighted average of top-N strategies (exponential MAE weighting)
6. **Submission**: Generates `submission.csv` for Kaggle

### Feature Engineering Techniques

- **Window aggregations**: mean, std, last, first, slope (linear regression against time)
- **Ratio features**: OUR/CER (respiration quotient), DO/OUR (oxygen utilization efficiency), feed/base ratio
- **Coefficient of variation**: `std / (mean + 1e-8)` for relative fluctuation within window
- **First-last difference**: captures directional change within the observation window
- **Target encoding**: out-of-fold encoding of `control_type` to prevent leakage
- **Data augmentation**: synthetic intermediate windows (15%, 25%) from 35% window to increase training data
- **Raman spectral statistics**: mean/std of top-varying PCs, SNV normalization

### Key Design Principles

- **No feature leakage**: `Offline.Penicillin.concentration.P_offline` is strictly excluded. No groupby-batch `transform('max')`. No `step_idx` or `t_rel` as features
- **Robustness**: all aggregations chain `.fillna(0).replace([np.inf, -np.inf], 0).clip(-1e6, 1e6)`
- **Conservative modeling**: LightGBM with `num_leaves=15`, `min_data_in_leaf=3`, L1/L2 regularization. No Optuna hyperparameter tuning (overfits fold splits on 45 batches)
- **Stratified CV**: replaced standard GroupKFold with target-stratified fold assignment for reliable evaluation

## Results

### Best MAE

| Evaluation Method | Strategy | MAE | Features |
|-------------------|----------|-----|----------|
| Standard GroupKFold CV | v28_lean70 | **3.81** | 67 |
| Stratified CV (honest) | v29_ultra_lean | **4.06** | 52 |
| Nested Stratified CV | v29_ultra_lean | **~4.3** | 52 |

> **Note**: Standard CV systematically underestimates MAE by ~0.5 due to easy-fold bias. Stratified CV provides honest evaluation.

### What Worked

- Keeping features under 55 (fewer features → better generalization on 45 batches)
- Ratio features (feed/base, OUR/DO, CER/OUR) consistently in top-10 importance
- Conservative LightGBM parameters (no tuning)
- Target encoding of control_type

### What Didn't Work

- CatBoost (symmetric trees over-regularize on 45 batches)
- Pseudo-labeling (only 2 high-confidence samples from test set)
- Multi-model ensemble stacking (model errors correlated > 0.96)
- Feature counts above 60 (all regressed in stratified CV)
- Optuna hyperparameter tuning (overfits fold splits)

## Phase 2

An improved version of this project lives at `drug-prophet-phase2/`, featuring:

- **Library-based architecture** (`lib/`): shared feature engineering modules instead of copy-paste strategies
- **Mandatory verification gates**: hard constraints in code (feature budget, multi-seed validation, statistical testing)
- **30+ seed robust evaluation**: paired t-test, Cohen's d, bootstrap CI, win rate for every strategy comparison
- **Nested CV**: outer stratified + inner standard GroupKFold for true out-of-sample estimates

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Place competition data in kaggle_upload/
# Expected: train_series.csv, train_labels.csv, test_series.csv, sample_submission.csv

# Run all strategies
python orchestrator.py

# Run with log-target transform
python orchestrator.py --log-target

# Run with stratified CV
python orchestrator.py --stratified
```

## Competition Details

| Phase | Dates |
|-------|-------|
| Round 1: Kaggle Submission | April 30 – June 30, 2026 |
| Round 2: Finalist Presentation Prep | July 1 – July 14, 2026 |
| Final Round: Online Presentation | July 15, 2026 |
| Results Announcement | July 20, 2026 |

**Final Ranking**: Private Leaderboard (60%) + Technical Review (40%)

## Citation

Dai Feng, Yu Jingquan, Zhang Yanqian, Shan Shu, Cao Conghan, Zhuang Xiaoming, Ma Yangle, Wu Xiaoting, Jiang Wenjiao, Xiang Shuhan, Wan Yi. *Mettler Toledo Industrial AI Challenge: Drug Prophet*. https://kaggle.com/competitions/mt-ai-innovation-challenge-drug-prophet, 2026. Kaggle.

## License

This project is for competition use. See competition rules for licensing and open-source obligations.

---

<h2 id="chinese">中文</h2>

## 项目概述

Drug Prophet（药物先知）是一个机器学习解决方案，旨在**仅利用发酵批次早期的时序观测数据**，预测工业补料分批发酵的**最终稳定青霉素浓度**。本项目是 Kaggle 上 [梅特勒-托利多工业 AI 挑战赛](https://kaggle.com/competitions/mt-ai-innovation-challenge-drug-prophet) 的参赛作品。

这是一个**软测量基准任务**：仅在复杂发酵批次的早期阶段（完整批次的 5%-35%），就要足够准确地估算最终产物浓度，以支撑实际运营决策——如早期故障检测、进料策略调整和批次优先级排序。

## 背景

基准数据集基于 Goldrick 等人 (2015) 描述的工业规模青霉素发酵模拟器 (IndPenSim)。它模拟了一个 **100,000 L 发酵罐**，使用产黄青霉菌 (*Penicillium chrysogenum*) 进行操作，捕捉了关键过程动态：

- 生物量增长与青霉素合成
- 氧气传质与溶解气体行为
- 粘度变化与 pH 控制
- 营养限制与底物消耗
- 典型过程扰动

在补料分批工艺中，进料流、空气、酸/碱和消泡剂持续调节。早期观测包含预测信号，但存在噪声且不完整——这使其成为一个具有挑战性的真实世界回归问题。

## 数据集

| 属性 | 值 |
|------|-----|
| 训练批次 | 45 |
| 测试批次 | 45（20 公开 + 25 私有）|
| 样本级特征 | 108 列 |
| 观测窗口 | 每批 4 个（5%, 10%, 20%, 35%）|
| 目标变量 | `target_stable_mean`（最终青霉素浓度）|
| 评估指标 | 平均绝对误差 (MAE) |

### 特征构成

- **7 个元数据字段**：sample_id, batch_id, control_type, window_pct, step_idx, t_rel, control_type_id
- **37 个工艺变量**：时间、通气速率、搅拌器转速、糖/酸/碱进料速率、温度、pH、溶解氧、摄氧率 (OUR)、CO₂释放率 (CER)、罐体积等
- **64 个 PCA 拉曼光谱分量**（`spc_001` 至 `spc_064`）：从 2,400 个原始光谱通道压缩而来
- **control_type**（批次级）：`recipe`（配方驱动）、`operator`（人工控制）、`apc`（先进过程控制）

### 核心挑战

- **极小样本量**：仅 45 个批次——所有操作必须高度保守
- **分布偏移**：公开排行榜使用较长窗口；私有排行榜使用较短窗口，且噪声和缺失更严重
- **控制类型异质性**：APC 批次产量系统性更高；recipe/operator 批次方差大得多
- **数据质量问题**：缺失值、区块性缺失段、数值扰动被有意保留

## 项目架构

```
drug-prophet/
├── orchestrator.py              # 主调度器：沙箱测试 + 交叉验证 + 排行榜
├── config.py                    # 全局配置与 LightGBM 参数
├── auto_evolve.py               # 遗传算法自动特征子集搜索
├── visualize.py                 # 可视化：MAE 趋势、策略对比、折间分布
├── strategies/                  # ~70 个特征工程策略（每个是独立的 .py 文件）
│   ├── baseline_01_minimal.py   # 最小基线 (~41 特征)
│   ├── baseline_02_standard.py  # 标准基线 (~56 特征)
│   ├── baseline_03_rich.py      # 富特征基线 (~72 特征)
│   ├── claude_v28_lean70.py     # 67 特征冠军策略 (标准 CV: MAE 3.81)
│   ├── claude_v29_ultra_lean.py # 52 特征 (分层 CV: MAE 4.06)
│   └── ...                      # 60+ 迭代策略
├── methodology/                 # 经验教训与评估方法论
│   ├── 01_mae_reliability_criteria.md
│   ├── 03_strategy_catalog.md
│   └── ...
├── kaggle_upload/               # 竞赛数据文件
├── runs/                        # 实验结果、排行榜、提交文件
├── models/                      # 保存的模型文件
└── notebooks/                   # 探索性数据分析
```

## 工作原理

### 调度器流水线

```
发现策略 → 沙箱测试 → 分层交叉验证 → 特征重要性 → 生成预测 → 集成融合
```

1. **策略发现**：扫描 `strategies/` 目录中含有 `extract_features()` 函数的 `.py` 文件
2. **沙箱测试**：模拟私有测试集条件（20% 批次截断、15% 随机噪声）验证鲁棒性——特征数 ≤ 80、NaN 率 < 15%、无 Inf
3. **分层 5 折交叉验证**：按目标值排序批次后轮转分配折，确保每折覆盖完整的产量范围。使用保守参数的 LightGBM 训练
4. **排行榜**：按 CV MAE 排序策略，追踪历史进展
5. **集成融合**：Top-N 策略的加权平均（基于 MAE 的指数权重）
6. **提交**：生成 Kaggle 提交文件

### 特征工程技术

- **窗口聚合**：均值、标准差、末值、初值、斜率（对时间线性回归）
- **比值特征**：OUR/CER（呼吸商）、DO/OUR（氧利用效率）、进料/碱比
- **变异系数**：`std / (mean + 1e-8)` 表示窗口内相对波动
- **首尾差异**：捕获观测窗口内的方向性变化
- **目标编码**：control_type 的折外编码，防止数据泄露
- **数据增强**：从 35% 窗口合成中间窗口（15%、25%）以增加训练数据
- **拉曼光谱统计**：高方差 PCs 的均值/标准差、SNV 归一化

### 核心设计原则

- **无特征泄露**：严格排除 `Offline.Penicillin.concentration.P_offline`。禁止按批次做 `transform('max')`。不使用 `step_idx` 或 `t_rel` 作为特征
- **数值鲁棒性**：所有聚合操作链式追加 `.fillna(0).replace([np.inf, -np.inf], 0).clip(-1e6, 1e6)`
- **保守建模**：LightGBM 使用 `num_leaves=15`、`min_data_in_leaf=3`、L1/L2 正则化。不做 Optuna 超参搜索（在 45 批次上会过拟合折划分）
- **分层交叉验证**：用目标分层折分配替代标准 GroupKFold，确保可靠评估

## 成绩

### 最佳 MAE

| 评估方式 | 策略 | MAE | 特征数 |
|----------|------|-----|--------|
| 标准 GroupKFold CV | v28_lean70 | **3.81** | 67 |
| 分层 CV（真实评估） | v29_ultra_lean | **4.06** | 52 |
| 嵌套分层 CV | v29_ultra_lean | **~4.3** | 52 |

> **注意**：标准 CV 因简单折偏差系统性低估 MAE 约 0.5。分层 CV 提供真实评估。

### 有效方法

- 特征数控制在 55 以内（特征越少 → 在 45 批次上泛化越好）
- 比值特征（feed/base、OUR/DO、CER/OUR）始终位于 top-10 重要性
- 保守的 LightGBM 参数（不做调优）
- control_type 的目标编码

### 无效方法

- CatBoost（对称树在 45 批次上过度正则化）
- 伪标签（测试集仅有 2 个高置信度样本）
- 多模型集成堆叠（模型误差相关性 > 0.96）
- 特征数超过 60（在分层 CV 下全部倒退）
- Optuna 超参调优（过拟合折划分）

## Phase 2 改进版

本项目的改进版位于 `drug-prophet-phase2/`，特点包括：

- **共享库架构**（`lib/`）：可复用的特征工程模块，替代复制粘贴式的策略文件
- **强制验证门控**：代码中的硬约束（特征预算、多种子验证、统计检验）
- **30+ 种子鲁棒评估**：每次策略比较均使用配对 t 检验、Cohen's d、Bootstrap 置信区间、胜率
- **嵌套交叉验证**：外部分层 + 内部标准 GroupKFold，获得真正的样本外估计

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 将竞赛数据放入 kaggle_upload/
# 预期文件：train_series.csv, train_labels.csv, test_series.csv, sample_submission.csv

# 运行所有策略
python orchestrator.py

# 使用对数目标变换
python orchestrator.py --log-target

# 使用分层交叉验证
python orchestrator.py --stratified
```

## 竞赛时间线

| 阶段 | 日期 |
|------|------|
| 第一轮：Kaggle 提交 | 2026 年 4 月 30 日 – 6 月 30 日 |
| 第二轮：决赛答辩准备 | 2026 年 7 月 1 日 – 7 月 14 日 |
| 决赛：线上答辩与评审 | 2026 年 7 月 15 日 |
| 结果公布 | 2026 年 7 月 20 日 |

**最终排名**：私有排行榜 (60%) + 技术评审 (40%)

## 引用

Dai Feng, Yu Jingquan, Zhang Yanqian, Shan Shu, Cao Conghan, Zhuang Xiaoming, Ma Yangle, Wu Xiaoting, Jiang Wenjiao, Xiang Shuhan, Wan Yi. *Mettler Toledo Industrial AI Challenge: Drug Prophet*. https://kaggle.com/competitions/mt-ai-innovation-challenge-drug-prophet, 2026. Kaggle.

## 参考文献

Goldrick, S., Ştefan, A., Lovett, D., Montague, G., & Lennox, B. (2015). The development of an industrial-scale fed-batch fermentation simulation. *Journal of Biotechnology*, 193, 70–82. https://doi.org/10.1016/j.jbiotec.2014.10.029
