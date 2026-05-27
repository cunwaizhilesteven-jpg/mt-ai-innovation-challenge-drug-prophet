# Drug Prophet — 项目状态报告 2026-05-19（更新）

## 当前最佳

```
Best MAE (5-Fold):  4.1212  — claude_spectral_metabolic_physics (冠军)
Best MAE (10-Fold): 4.1487  — claude_v9_feature_selection (泛化最优)
Champion Features:  80 (process window agg + Raman spectral + physics, 位置截断)
Model: LightGBM, 5-Fold / 10-Fold GroupKFold by batch_id
```

## 快速启动

```bash
cd d:\projecttttt\mt-ai-innovation-challenge-drug-prophet

# 单次评估所有策略
python orchestrator.py

# 带 log target 变换
python orchestrator.py --log-target

# Optuna 调参
python models/optuna_tuner.py --strategy claude_spectral_metabolic_physics --trials 30

# 机械进化
python auto_evolve.py

# Claude API 进化
python auto_evolve_claude.py

# 全自治循环（8小时）
python evolve_loop.py
```

## 全部策略排名（5-Fold + 10-Fold）

| 策略 | 5-Fold MAE | 10-Fold MAE | 特点 |
|------|-----------|-------------|------|
| **claude_spectral_metabolic_physics** | **4.12** | 4.32 | 冠军：11 过程变量 × 7 特征，位置截断 |
| **claude_v9_feature_selection** | 4.47 | **4.15** | Top 80 特征选择（10-fold 最优！） |
| claude_v3_hybrid_ratios | 4.44 | 4.18 | 冠军 + 21 aa_ 比率，3 比率 × 7 变体 |
| claude_v2_interactions | 4.46 | 4.19 | 10 变量 + std + 2 比率 |
| claude_v4_lean_ratios | 4.44 | 4.26 | 2 比率，排除 Time/Water，含 ctrl |
| claude_v7_rq_only | 4.49 | 4.27 | 论文 RQ 特征，10 过程变量 |
| creative_04_per_ctrl | 4.40 | 4.45 | 按 control_type 做交叉特征 |
| claude_v8_rq_no_eld | 4.56 | 4.34 | 冠军 + RQ，删除 early_late_diff |
| baseline_03_rich | 4.52 | 4.37 | 工艺 mean+std+last + 7 Raman + 5 比率 |
| creative_01_ctrl_norm | 4.55 | 4.33 | 按 control_type 做 z-score 归一化 |
| creative_03_raman_focused | 4.56 | 4.35 | Raman 为主，20 PCs mean+std |
| creative_02_heat_physics | 4.58 | 4.30 | 热量物理为主 |
| claude_v6_paper_physics | 4.53 | 4.42 | RQ + DO2 stress + O2 balance（DO2 零重要性） |
| claude_v5_pure_champion_fix | 4.58 | 4.44 | 冠军 - Time/Water（反降！） |
| baseline_01_minimal | 4.59 | 4.39 | 工艺 mean only |
| creative_05_no_sparse | 4.64 | 4.29 | 去掉稀疏离线变量 |
| baseline_02_standard | 4.64 | 4.36 | 工艺 mean+std |
| trajectory_dynamics | 4.65 | 4.45 | 轨迹加速度/曲率（不推荐） |

## 5-Fold vs 10-Fold 差异

**关键发现**：冠军在 5-Fold 下最优，但 v9 特征选择在 10-Fold 下明显更好。

- 5-Fold：36 训练 batch / 9 验证 batch。冠军"幸运"地匹配了这个 split
- 10-Fold：40-41 训练 batch / 4-5 验证 batch。评估更稳定，v9 泛化更好
- **结论**：如果比赛固定 seed=42 的 5-fold，提交冠军。如果 fold 方式不确定，v9 更安全。

## 论文分析成果（Goldrick et al., 2015, J. Biotechnology）

分析了 IndPenSim 模拟器的底层机理模型：

### 有效发现
- **RQ (CER/OUR)** — 论文 Eq. 32 直接定义，是发酵头号代谢指标。v6/v7 验证了 RQ 在 Top 20 中持续占据 7 席
- **关键产率系数**（Table 2）：Y_s/X=1.85, Y_s/P=0.9, Y_O2/X=650 mg/g, Y_O2/P=160 mg/g, Y_Q/X=25 kJ/g
- **临界 DO₂ 阈值**：30% 抑制青霉素生产，10% 抑制生物量生长（Vardar & Lilly 1982）

### 无效发现
- **DO₂ stress tanh 公式**（Eq. 18-19）：全部零重要性。mg/L → %sat 转换不准或数据始终在安全范围
- **DO₂ supply/demand balance**：零重要性
- **kLa 效率代理变量**：零重要性

### 未能使用的机理
- 结构化生物量模型（A0/A1/A3/A4 四区域）— 数据中无对应标签
- PAA 抑制模型（Eq. 26-27）— PAA 在数据中是稀疏离线测量
- 粘度-kLa 耦合 — 粘度数据太稀疏

## 特征工程迭代记录

### v2：std + 比率（4.46）
- 只选 10 个过程变量，加了窗口内 std 和交叉比率
- 失败原因：过程变量覆盖面不够（冠军有 11 个完整变量）

### v3：冠军 + 21 个比率（4.44）
- 3 个比率（feed_per_rpm, air_per_rpm, heat_cool_ratio）× 7 变体 = 21 aa_ 特征
- **比率特征重要性极高**（feed_per_rpm_max_change = 14.6, #1），但 21 个太多导致过拟合

### v4：2 个比率 + ctrl（4.44）
- 排除 Time/Water 零重要性特征，保留 2 个比率
- ctrl 特征占 3 槽位但 ctrl_operator/ctrl_recipe 零重要性

### v5：纯冠军修复（4.58，最差！）
- 仅排除 Time/Water，不加任何新特征
- **反直觉**：删除零重要性特征让 MAE 上升 0.46
- 说明 Time/Water 在 80 特征中充当了正则化噪声

### v6：论文物理特征（4.53）
- RQ + DO2 stress + O2 balance × 7 变体 = 21 纸特征
- **RQ 有效**（7/20 Top），**DO2 stress 全零**（浪费 14 槽位）

### v7：仅 RQ（4.49）
- 7 个 RQ 特征 + 10 过程变量
- RQ 在 Top 20 占 7 席但牺牲了一个过程变量

### v8：冠军 + RQ - early_late_diff（4.56）
- 删除所有 early_late_diff 腾空间给 RQ
- **early_late_diff 很重要**，删除代价 0.44 MAE

### v9：特征选择（5-fold: 4.47 / 10-fold: **4.15 最优**）
- 从冠军全部 248 特征中用 5-fold CV LightGBM 重要性选出 Top 80
- 包含了被冠军截断的重要特征：DO2、Offline.Biomass、OUR、raman_slope、pH、Oil、NH3 等
- **10-fold 下是全局最优**，证明特征选择真实有效

## 墙在哪里

### 根本瓶颈：80 特征限制 + 45 batch 小样本

冠军生成 248 个特征但只用前 80 个（按列顺序，非质量）。任何新特征必须替换等量现有特征。由于冠军已在 80 特征空间中占据"幸运点"，任何改动在 5-fold 下均导致 MAE 上升。

### Fold 难度分析（5-Fold）

| Fold | target std | MAE (冠军) | 特点 |
|------|-----------|-----------|------|
| Fold 4 | 2.6 | 2.58 | APC 为主，target 集中 |
| Fold 2 | 5.3 | 2.76 | 冠军的"魔术 fold" |
| Fold 1 | 5.6 | 3.63 | |
| Fold 3 | 7.3 | 5.60 | recipe/operator 为主 |
| Fold 5 | 7.6 | 6.03 | recipe/operator，方差最大 |

冠军在 Fold 2 上 2.76 的成绩是其他所有策略（3.7-4.1）无法复现的。

## 已确认失败的方向

### 特征层面
- Raman × Process 交叉特征 → 4.47
- 去 Raman 只留工艺变量 → 4.46
- 轨迹形状（加速度/曲率）→ 4.65
- Per-control-type 分组建模 → 4.40
- 窗口内 std 特征 → 未超越冠军
- 交叉变量比率（feed_per_rpm, air_per_rpm）→ 重要但过拟合
- 论文 DO2 stress 阈值 → 零重要性
- 论文 kLa 效率代理 → 零重要性
- 删除零重要性特征（Time/Water）→ 反降
- 删除 early_late_diff → 代价 0.44 MAE
- 加入 ctrl 特征 → ctrl_operator/ctrl_recipe 零重要性
- 特征选择 Top 80（5-fold 下）→ 4.47

### 模型层面
- log(target) 变换 → 4.31
- XGBoost → 4.55
- LGB + XGB 集成 → 4.54
- 200 轮 Optuna → 无提升
- 多模型 Stacking → 更差

## 沙箱崩溃列表

| 策略 | 崩溃原因 |
|------|---------|
| claude_metabolic_quotient_physics | `isinf` 不支持输入类型（混合 int/float） |
| claude_physics_mass_energy_balance | `Temperature.T.` 列不存在（应为 `Temperature.T.K.`） |
| claude_claude_raman_physics_flux | `spc_006` 不存在 |
| claude_raman_control_interaction_phys | PCA 输入含 NaN |
| claude_metabolic_heat_flux_balance | `sample_id` 缺失 |
| claude_raman_physics_spectral_dynamic | `sample_id` 缺失 |
| claude_claude_raman_spectral_phase_ph | `sample_id` 缺失 |
| evolved_01_auto | 特征数 82 > 80 |

## 关键文件

```
orchestrator.py          # 主调度器
config.py                # 全局配置（N_FOLDS=5, FEATURE_LIMIT=80）
auto_evolve.py           # 机械进化
strategies/              # 策略文件（27 个）
  claude_spectral_metabolic_physics.py  # 冠军
  claude_v9_feature_selection.py        # 特征选择（10-fold 最优）
  claude_v2~v8_*.py                     # 进化迭代记录
runs/                    # 按时间戳组织的运行记录
  leaderboard.json       # 全局排行榜
  full_feature_ranking.json  # 248 特征完整重要性排名
  all_champion_features.parquet  # 冠军全部 248 特征
Thedevelopmentofanindustrial-scalefed-batchfermentation.pdf  # Goldrick et al. (2015)
```

## 数据认知

- 45 个工业发酵批次，4 个时间窗口 (5%, 10%, 20%, 35%)
- 108 列：7 元数据 + 37 工艺变量 + 64 Raman PCA
- 3 种 control_type：recipe (15), operator (15), apc (15)
- Target 范围：10-34 g/L（P_offline 均值）
- 关键泄漏列：`Offline.Penicillin.concentration.P_offline`、`Penicillin.concentration.P.g.L.`
- 元数据排除：`step_idx`, `t_rel`, `sample_id`, `batch_id`, `window_pct`

## 如果还要继续优化

1. **CatBoost** — 需安装。小样本上有时优于 LGB
2. **递归特征消除 (RFE)** — 迭代删除最不重要特征，比单次重要性排名更精确
3. **10-Fold 特征选择** — 用 10-fold 重要性排名重新做 v9，可能在 5-fold 下也表现更好
4. **集成 v9 + 冠军** — 两个互补策略的加权平均
5. **伪标签** — 用冠军预测测试集，高置信度样本反哺训练
6. **不同随机种子** — 用 seed=0/123/999 分别跑 5-fold，取平均
