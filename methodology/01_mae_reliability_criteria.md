# MAE 可靠性判断标准

## 为什么标准 CV 不可靠

### 问题 1：GroupKFold 天然不均衡

45 个 batch 随机分 5 fold，必然出现"简单 fold"和"困难 fold"：

```
标准 GroupKFold (seed=42):
  Fold 1: target=[14.3-29.2]  中 etc
  Fold 2: target=[15.6-31.9]  中 etc
  Fold 3: target=[11.4-34.0]  含极低产
  Fold 4: target=[25.9-34.0]  ← 全高产！MAE 虚低
  Fold 5: target=[10.6-33.7]  含极低产
```

Fold 4 没有任何低产 batch，MAE 只有 2.5，而 Fold 5 有最低产 batch，MAE 高达 6.5。平均 MAE 被 Fold 4 拉低 ~0.5。

### 问题 2：Optuna 调参会过拟合 fold split

用标准 GroupKFold 做 Optuna 调参：
- Optuna 找到"在特定 fold 划分下最好"的参数
- 换一组 fold 划分，这些参数可能更差
- 嵌套 CV 暴露真实差距：4.17 → 4.83（+0.66）

### 问题 3：target encoding 的 fold 一致性

如果 target encoding 用的 fold 和模型 CV 的 fold 不同，会造成数据泄露或评估偏差。

---

## 可靠 MAE 的四层验证

### 第 1 层：分层 CV（必须）

```python
def create_stratified_folds(groups, y, n_splits=5):
    """按 target 排序后轮转分配，确保每 fold 含各类 batch"""
    batch_targets = y.groupby(groups).mean()
    sorted_batches = batch_targets.sort_values().index.values
    fold_map = {b: i % n_splits for i, b in enumerate(sorted_batches)}
    return np.array([fold_map[g] for g in groups])
```

**通过标准**：每 fold 的 target range 应覆盖 [最低 ~11-15, 最高 ~32-34]

### 第 2 层：多 seed 验证（必须）

用 30+ 个不同 random seed 跑分层 CV，报告均值和标准差。

**通过标准**：
- Std across seeds < 0.10
- 不同 seed 下策略排名稳定

### 第 3 层：嵌套 CV（推荐）

外层分层 CV，内层标准 GroupKFold。防止任何 fold 信息泄露。

```python
# Outer: stratified folds
# Inner: standard GroupKFold on training portion
# 真正的 out-of-sample 评估
```

**通过标准**：嵌套 CV MAE 与分层 CV 差距 < 0.3。差距过大说明模型对 fold 划分敏感。

### 第 4 层：统计检验（确认改进时）

当比较两个策略时：

```python
from scipy import stats

# 30+ seed 配对检验
diff = mae_strategy_a - mae_strategy_b
t_stat, p_value = stats.ttest_1samp(diff, 0)

# 要求：
# - p_value < 0.05（差异统计显著）
# - Cohen's d > 0.5（中等以上效应量）
# - Bootstrap 95% CI 不包含 0
# - 胜率 > 70%
```

**通过标准**：四项全部满足才声称"改进"。

---

## 提交前的预测稳定性检查

### 检查 1：多 seed 预测一致性

用 8+ 个 seed 分别训练全量模型、预测测试集：

```python
for seed in seeds:
    model = LGBMRegressor(random_state=seed)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
```

**通过标准**：
- Per-sample std across seeds < 1.0（均值应 < 0.5）
- 预测范围覆盖训练集 target 范围的至少 60%

### 检查 2：回归均值检测

如果模型预测范围显著窄于训练集 target 范围，说明存在严重的回归均值问题。

**通过标准**：
- `pred_range / train_range > 0.5`
- 如果 < 0.3（如 v29 的 [19.2, 23.8] vs [10.6, 34.0]），模型无法预测极端工况，提交风险高

### 检查 3：控制类型分布一致性

测试集的 ctrl_type 分布应接近训练集。如果测试集全是 apc（高产），模型会表现好；如果全是 recipe（波动大），模型会翻车。

---

## 决策矩阵

| 分层 CV | 多 seed std | 嵌套 CV 差距 | 预测范围比 | 结论 |
|---------|-----------|-------------|-----------|------|
| < 4.0 | < 0.08 | < 0.3 | > 0.5 | 可提交，置信度高 |
| < 4.5 | < 0.10 | < 0.4 | 0.3-0.5 | 可提交，有风险 |
| < 5.0 | < 0.15 | < 0.5 | < 0.3 | 提交风险大 |
| > 5.0 | > 0.15 | > 0.5 | < 0.3 | 不建议提交 |

## v29 当前状态

| 检查项 | 值 | 判定 |
|--------|-----|------|
| 分层 CV MAE | 4.06 | 中等 |
| 多 seed std | 0.07 | 通过 |
| 嵌套 CV 差距 | ~0.25 | 通过 |
| 预测范围比 | 4.6/23.4 = 0.20 | **严重不通过** |
| 预测 std | 0.58 | 通过 |

**v29 的主要风险是预测范围过窄**——模型无法区分极端高产和极端低产的测试 batch。如果测试集分布接近训练集均值（26 附近），v29 表现会好。反之会翻车。
