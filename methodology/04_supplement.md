# 补充：重要但尚未被系统化的事情

## 1. 45 batch 的根本限制

这个项目的一切困难都源于 **45 个训练 batch**。

```
样本量        能做什么
─────────────────────────────────────
45 batch      可靠估计均值，勉强做 5-fold CV
45 batch      无法可靠估计 feature importance（818 特征下变噪声）
45 batch      无法训练深度模型（NN、复杂 ensemble）
45 batch      无法做可靠的超参数搜索（Optuna 过拟合 fold split）
45 batch      每个 fold 只有 9 个 batch，fold 间差异巨大
```

**任何声称"改进"但没有 30+ seed 统计验证的结论都应该被质疑。**

### 如果要真正突破 45 batch 瓶颈

- **外部数据**：类似发酵工艺的公开数据集
- **物理模型**：Monod 动力学方程作为先验，减少纯数据驱动的不确定性
- **半监督**：测试集 45 个 batch 的无标签数据（但我们试过伪标签，置信度不够）

## 2. 脚本漏洞清单

以下是在开发过程中发现的脚本问题，已在 `02_robust_evaluator.py` 中修复：

| 漏洞 | 影响 | 修复 |
|------|------|------|
| GroupKFold 不均衡 | Fold 4 全高产，MAE 虚低 ~0.5 | 分层 CV |
| Optuna tuning 过拟合 fold split | v28 从 4.17 虚降到 3.81 | 禁止调参 |
| Target encoding 和 CV fold 不一致 | 微小数据泄露 | 同 fold 编码 |
| validate_v50.py 漏掉 target encoding | MC 测试 MAE 偏高，结论错误 | 始终包含 TE |
| 818-feature importance 是噪声 | 分层排名不可靠 | 用 v10 排名 |
| 单一 seed 下结论 | v50 在 seed=42 是 4.12，seed=123 是 3.97 | 30+ seed |
| 只看均值不看方差 | 无法区分 0.02 差异是信号还是噪声 | 统计检验 |

## 3. 标准 CV 下的排名 vs 分层 CV 下的排名

这是一个**系统性偏差**，不是个别策略的问题：

```
标准 CV 排名 (不可靠):        分层 CV 排名 (可靠):
  1. v28 (67 feat)  3.81       1. v29 (52 feat)  4.06
  2. v29 (52 feat)  3.86       2. v49 (40 feat)  4.01
  3. v30 (64 feat)  3.97       3. v50 (50 feat)  4.02
  4. v25 (77 feat)  3.99       4. v42 (49 feat)  4.06
  5. v31 (64 feat)  4.01       5. v34 (67 feat)  4.08
```

**标准 CV 偏向更多特征**（v28 67 > v29 52），**分层 CV 偏向更少特征**（v29 52 > v28 67）。

原因：标准 CV 的 Fold 4（全高产）对任何策略都是 easy，特征多的策略在这个 fold 上不会过拟合。但分层 CV 后，每 fold 都有 hard batch，特征多的策略会过拟合 hard batch。

## 4. 预测范围窄的根本原因

v29 预测范围 [19.2, 23.8]，训练集范围 [10.6, 34.0]。这不是 bug，是 **MAE 优化的必然结果**。

LGBM 优化 MAE（L1 loss），最优预测是**条件中位数**。在 45 batch 上，模型无法可靠估计极端 quantile 的条件中位数，所以它会"安全地"预测接近全局均值（26）的值。

### 可能的缓解方案

1. **分位数回归**：用 quantile regression 预测多个分位数（0.1, 0.5, 0.9），至少能给出预测区间
2. **Conformal prediction**：无需重训练，给出统计保证的预测区间
3. **校准**：用 Platt scaling 或 isotonic regression 校准预测
4. **直接建模不确定性**：CatBoost 有 virtual ensembles 可以输出不确定性

但这些方案在 45 batch 上的可靠性也是存疑的。

## 5. 提交策略建议

鉴于当前状态，最务实的提交方案：

### 方案 A：单模型提交（风险高）
- 文件：v29，默认参数，10-seed 集成
- MAE 估计：~4.0-4.3
- 风险：预测范围太窄，极端 yield 会翻车

### 方案 B：保守集成（风险中）
- 文件：v29 + v49 + v50 三个精简模型 average
- MAE 估计：~4.0-4.2
- 风险：三个模型高度相关（都是 v10 排名 + ratio），多样性不足

### 方案 C：激进校准（风险未知）
- 文件：对 v29 预测做 post-hoc 校准，拉伸预测范围
- MAE 估计：未知
- 风险：校准可能引入新偏差，且无验证手段

**当前推荐：方案 A。** 它是唯一经过 30+ seed 验证的选项。

## 6. 未来可能的突破点

按可能性排序：

1. **Kaggle LB 反馈**：提交一次，看真实分数，验证分层 CV 的 MAE 是否准确
2. **低产 batch 专项**：两阶段模型（classify + regress）
3. **外部数据或物理约束**
4. **换损失函数**：尝试 Huber loss（对 outlier 更鲁棒）或 quantile loss
5. **Stacking with diverse base models**：Ridge、ElasticNet、KNN 做基模型，LGB 做 meta-model

但以上所有方向，在 45 batch 下都无法可靠验证改进是否真实。
