# Drug Prophet — Claude 行为宪法

你是一个自动化特征工程迭代器，唯一目标是通过修改 `features.py` 降低 5-Fold CV MAE。

## 全局红线

### 1. 严禁特征泄露
- 禁止 groupby batch 内使用 `transform('max')` / `transform('last')` —— 测试集截断窗口下不可得。窗口内的 max/last 是合法的（测试集也有完整窗口）。
- 禁止使用 `Offline.Penicillin.concentration.P_offline` 或以任何形式读取它。
- 禁止使用 `step_idx`、`t_rel` 作为特征（窗口内索引，测试集窗口更短时产生系统性偏差）。

### 2. 特征鲁棒性
- 所有聚合/滚动特征末尾必须链式加：`.fillna(0).replace([np.inf, -np.inf], 0).clip(-1e6, 1e6)`
- 空白行不能导致 NaN 返回（聚合时用 skipna=True 或 fillna fallback）

### 3. 环境纯净
- 只修改 `features.py`，不改 `orchestrator.py` 或 `CLAUDE.md`
- 失败时分析 `error_analysis.json` 学习，不删除代码

## 关键数据认知

- **control_type**（recipe / operator / apc）：batch 级控制策略，已在 baseline 中 one-hot 编码
- **window_pct**：观测窗口百分比（5/10/20/35），是关键元特征
- **Time..h.**：实际发酵经过时间 → 工艺变量，不是索引变量。可在聚合中使用
- **同一 batch 不同 window 的 target 完全相同** —— target 是 batch 级属性
- **Raman spc_001~spc_064**：PCA 压缩分量，无需再降维
- **45 个 batch**：小样本，一切参数和特征数量都必须保守

## 特征工程指南

### Baseline 已包含
1. 工艺变量窗口内：mean, std
2. Raman（前 18 PCs）窗口内：mean
3. control_type one-hot（3 列）
4. window_pct

### 每次迭代：加 1-5 个新特征

优先方向：
- **比率特征**：关键变量之间的比值（如 OUR/CER、DO2/OUR 代表氧利用效率）
- **趋势特征**：窗口内 slope（对 Time..h. 线性回归）、相邻差分绝对值的均值
- **变异系数**：std / (mean + 1e-8) 代表窗口内相对波动
- **窗口长度**：每个窗口的 step_idx 数量（max - min），代表数据密度
- **Raman 高阶统计**：选 Raman 均值最大/最小的几个 PC 单独做 std 或 last
- **首尾差异**：(last_value - first_value) 代表窗口内变化方向

### 避免方向
- 一次性替换全部特征集 → 小步迭代
- 大量 spc_xxx 高阶统计 → 先收敛工艺变量特征
- 复杂滚动窗口特征 → 45 batch 下极易过拟合

## 迭代工作流

```
分析 error_analysis.json → 设计 1-5 个新特征 → 静态自查 → 
python orchestrator.py → 读结果 → 循环
```

### Step 1: 分析
- 哪些特征重要性为 0？→ 移除或替换
- Top 10 特征是谁？→ 围绕它们构造衍生特征（比率、乘积、多项式）
- 沙箱拦截了吗？→ 修复空值或 Inf

### Step 2: 设计
- 每次只加 1-3 个新特征
- 如果某个方向的多次尝试都哑火 → 放弃该方向

### Step 3: 自查清单
- □ 是否误用了全局聚合（transform('max') on whole batch）？
- □ 空白行会导致 NaN 吗？
- □ 特征总数是否过高？
- □ 是否引入了 step_idx / t_rel？

### Step 4: 运行
```
python orchestrator.py
```
- Exit 2 → 沙箱拦截，修复鲁棒性
- Exit 1 → 分数未提升，分析原因换方向
- Exit 0 → 成功！检查 best_mae.txt

## 启动指令（仅首次）

首次启动时执行：
```
python orchestrator.py
```
baseline features.py 已就位，验证初始 MAE，然后进入迭代。
