# 项目审计修正：真正的坑在哪里

## 关于 target encoding 泄露——这个说法是错的

**orchestrator 的标准 CV 路径没有 target encoding 泄露。**

原因：`add_target_encoding_cv` 和主 CV 都使用 `GroupKFold(n_splits=N_FOLDS)`，GroupKFold 是确定性的（不依赖 random state），所以两个实例产生完全相同的 fold splits。target encoding 是正确 out-of-fold 的。

这条审计结论是错误的，不要被误导。

**但是**：`validate_v50.py` 的 Monte Carlo 部分确实漏掉了 target encoding（写了 `# Skip target encoding for speed`），`honest_benchmark.py` 的嵌套 CV 可能因为 fold 嵌套而产生间接泄露。这些是具体脚本的 bug，不是系统性问题。

---

## 真正的坑（按严重程度排序）

### 坑 1：Optuna 调参对 fold split 过拟合（最严重）

**所有 9 个 tuned params 文件都是过拟合产物。**

tune_strategy.py 在同样的 5 个 fold 上跑 50 次 Optuna 试验。Optuna 找到的参数让特定 fold 划分下的 MAE 最低，但换一组 fold 划分这些参数反而有害。

证据：
```
v29 默认参数 + 分层 CV: 4.06
v29 调参后 + 分层 CV: 4.11  ← 调的参反而更差！
v28 默认参数 + 分层 CV: 4.13
v28 调参后 + 分层 CV: 4.16  ← 调的参反而更差！
```

**所有 9 个 best_params/*.json 都应该被视为不可靠。**

调参文件共同特征：lr 0.08-0.13（默认 0.02 的 4-6 倍），L1/L2 接近 0（1e-5 ~ 1e-8），树深 6-9，叶子数 17-62。这是典型的"记住 fold split 而不是学到模式"的参数组合。

**教训**：45 batch 下 Optuna 调参是一条歧途。应该固定使用保守参数（lr=0.02, num_leaves=15, l1=0.1, l2=0.1），把精力放在特征工程上。

### 坑 2：GroupKFold 导致 fold 不均衡（次严重）

```
标准 CV Fold 4: target=[25.9-34.0]  ← 全高产 batch！
标准 CV Fold 5: target=[10.6-33.7]  ← 含最低产 batch
```

Fold 4 的 MAE 只有 2.5，Fold 5 的 MAE 6.5。平均 MAE 被 Fold 4 拉低了约 0.5。

这个偏差是**系统性的**：每次跑标准 CV 都会有一个"easy fold"（恰好分配了较多高产 batch），导致 MAE 系统性低估。

**教训**：必须用分层 CV（按 target 排序后轮转分配 fold），确保每 fold 都有低/中/高产 batch。

### 坑 3：单 seed 下结论（常见但致命）

orchestrator 固定 seed=42。v29 在 seed=42 下幸运地得到 3.95，但在 30 seed 平均下只有 4.11（tuned）或 4.06（default）。

单 seed 下 "v50 比 v29 好 0.03" 在 50 seed 统计检验下 p=0.17，完全不显著。

**教训**：任何结论必须至少 30 seed 验证 + 统计检验。小于 0.1 的 MAE 差异在 45 batch 下几乎肯定是噪声。

### 坑 4：818 特征的 feature importance 是噪声

generate_stratified_ranking.py 在 818 个特征上跑分层 CV，所有特征 importance 在 0.4-3.0 之间——几乎是均匀噪声。

基于此的分层排名（v51 使用的）和 v10 排名相比换了 27/52 个特征，效果反而更差（4.16 vs 4.06）。

**教训**：feature importance 只有在特征数 << 样本数时才可靠。45 batch 下，特征数应 < 80。

### 坑 5：validate_v50.py 漏掉 target encoding

Monte Carlo 50 次测试中跳过了 target encoding（代码注释 "Skip target encoding for speed"），导致：
- MAE 偏高（4.25 vs 正确的 4.02）
- v29 和 v50 的差异完全消失

这个 bug 让我们一度得出"v29 和 v50 完全相同"的错误纠正结论，后来重新带 TE 跑 50 seed 才发现 v29 确实略优。

### 坑 6：feature_ranking_10fold.json 的循环性

v10 排名是在 80 个特征（v10 策略）上生成的，但 v29 用这个排名选 52 个特征。排名高的特征可能部分因为与未选入特征之间的交互，导致选入后效果不如预期。

### 坑 7：orchestrator 会自动加载 tuned params

```python
tuned_params_path = BEST_PARAMS_DIR / f"{strategy_name}.json"
if tuned_params_path.exists():
    params.update(...)
```

任何策略如果存在同名的 best_params 文件，orchestrator 会自动用 tuned params。这导致：
- 同一策略在不同时间跑出不同 MAE（取决于 best_params 是否存在）
- 我们一度以为 v29 的 3.95 是默认参数跑出来的，实际是 tuned params

**解决**：删除所有 best_params/*.json，或添加 `--no-tune` 标志。

### 坑 8：config.py 默认参数不适合小样本

```python
FEATURE_LIMIT = 80       # 180 样本 / 80 特征 = 2.25，远低于推荐 5-10
min_data_in_leaf = 3     # 3 个样本就可以建叶子节点——等于背数据
bagging_freq = 1         # 每轮都 bagging，但只有 36 个 batch 可用
```

这些默认值在 45 batch 下过于激进。

---

## 本项目正确的技术栈

如果从零开始，应该这样设计：

### 评估管线
```
1. 分层 CV（target 排序轮转）— 消除 fold 不均衡
2. 默认保守参数 — 不调参
3. 30+ seed 验证 — 量化方差
4. 配对统计检验 — 确认改进非偶然
5. 嵌套分层 CV — 最终 honest estimate
6. 预测稳定性检查 — 提交前必做
```

### 特征工程
```
1. 工艺变量比值（feed/base, OUR/DO）— 验证最有效
2. 窗口聚合（mean, trend, max_change）— 稳定有效
3. Raman 基础特征（slope, curvature, energy）— 中等有效
4. 特征数控制在 40-55 — 分层 CV 下的最优区间
```

### 不该做的事
```
1. Optuna 调参 — 过拟合 fold split
2. 单 seed 下判断 "XX 比 YY 好" — 噪声
3. 堆超过 60 个特征 — 分层 CV 下全倒退
4. 相信标准 CV 的绝对 MAE — 系统性低估 0.3-0.5
5. 在 818 特征上做 feature importance — 全部噪声
```

---

## 需要重评的策略

以下策略在标准 CV 下评估过，**可能需要分层 CV 重评**：

| 策略 | 标准 CV | 特征数 | 备注 |
|------|---------|--------|------|
| v10_10fold_selection | 4.31 | 80 | 第一个用 v10 排名的，可能是分层 CV 下的有力竞争者 |
| creative_04_per_ctrl | 4.40 | 74 | per-control-type 建模，可能受益于分层 CV |
| creative_02_heat_physics | 4.58 | 67 | 热物理特征，未在分层 CV 下测过 |
| trajectory_dynamics | 4.63 | 80 | 轨迹动力学，需分层 CV 验证 |
| v46-v47 | 沙箱失败 | 318/196 | 需要加特征选择后重评 |

## 需要删除的文件

建议删除（过拟合参数，会误导后续开发）：
```
runs/best_params/*.json          # 全部 9 个 tuned params 文件
runs/best_mae.txt                # 记录的是过拟合的 3.81
runs/leaderboard.json            # 记录的是过拟合的排名
runs/feature_ranking_stratified.json  # 基于 818 特征的噪声排名
```
