# 新项目初始化清单

> 从 Drug Prophet 项目的所有弯路中提炼。每一条都是踩过的坑。

---

## 第 0 步：项目骨架

```bash
mkdir new-project
cd new-project
mkdir strategies runs data methodology
```

### 必须创建的文件

| 文件 | 内容 | 来源 |
|------|------|------|
| `config.py` | 路径、参数、seed | 用下方模板 |
| `data/train_series.csv` | 训练时序数据 | 比赛提供 |
| `data/train_labels.csv` | 训练标签 | 比赛提供 |
| `data/test_series.csv` | 测试时序数据 | 比赛提供 |
| `data/sample_submission.csv` | 提交格式 | 比赛提供 |
| `requirements.txt` | 依赖及版本 | `pip freeze` |
| `methodology/02_robust_evaluator.py` | 核心评估器 | 直接复制 |
| `README.md` | 快速开始 | 见下方模板 |

### config.py 模板

```python
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
STRATEGIES_DIR = ROOT / "strategies"
RUNS_DIR = ROOT / "runs"

FEATURE_LIMIT = 60                # 特征数 ≤ 样本数/5
N_FOLDS = 5                       # 每 fold 至少 5 个 group
SEED = 42                         # 全局随机种子

# 保守参数——不要调！
LGB_PARAMS = {
    'objective': 'regression_l1',
    'metric': 'mae',
    'learning_rate': 0.02,
    'num_leaves': 15,
    'max_depth': 5,
    'min_data_in_leaf': 5,         # 从 3 改为 5
    'feature_fraction': 0.6,       # 从 0.7 降低
    'bagging_fraction': 0.7,       # 从 0.8 降低
    'bagging_freq': 3,             # 从 1 改为 3
    'lambda_l1': 0.5,              # 从 0.1 增大
    'lambda_l2': 0.5,              # 从 0.1 增大
    'verbose': -1,
    'n_estimators': 500,
    'random_state': SEED,
}

# 泄露列（特定于比赛，需根据实际数据调整）
LEAKAGE_COLS = []
```

### README.md 模板

```markdown
# {项目名}

{一句话描述}

## 快速开始

```bash
pip install -r requirements.txt
python methodology/02_robust_evaluator.py --strategy v1_baseline
python methodology/02_robust_evaluator.py --submit v1_baseline
```

## 文件结构

- `strategies/` — 特征工程策略，每个文件一个策略
- `methodology/` — 评估工具和方法论文档
- `data/` — 比赛数据
- `runs/` — 运行结果（自动创建）

## 评估标准

本项目使用分层 CV + 30 seed 验证。不依赖标准 GroupKFold 或 Optuna 调参。
详情见 `methodology/01_mae_reliability_criteria.md`。
```

---

## 第 1 步：Baseline 策略

创建 `strategies/v1_baseline.py`：

```python
# Name: v1_baseline
# Hypothesis: Basic mean aggregations per window. Establish the floor.
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'window_pct', 'step_idx', 't_rel']

def extract_features(df):
    # 1. 识别列类型
    process_cols = [c for c in df.columns if c not in SKIP and not c.startswith('spc_')]
    raman_cols = [c for c in df.columns if c.startswith('spc_')]
    
    # 2. 窗口内聚合
    grouped = df.groupby(['batch_id', 'window_pct'])
    window_features = []
    for (batch, window), group in grouped:
        feat = {'batch_id': batch, 'window_pct': window}
        for col in process_cols:
            v = group[col].dropna().astype(float).values
            feat[f'{col}__mean'] = np.mean(v) if len(v) > 0 else 0.0
        for col in raman_cols:
            v = group[col].dropna().astype(float).values
            feat[f'{col}__mean'] = np.mean(v) if len(v) > 0 else 0.0
        window_features.append(feat)
    
    # 3. 窗口间 pivot
    df_w = pd.DataFrame(window_features)
    results = []
    for batch in df_w['batch_id'].unique():
        bd = df_w[df_w['batch_id'] == batch]
        feat = {'batch_id': batch}
        for col in [c for c in df_w.columns if c not in ['batch_id', 'window_pct']]:
            vals = []
            for w in [5, 10, 20, 35]:
                wd = bd[bd['window_pct'] == w]
                if len(wd) > 0:
                    v = wd[col].values[0]
                    vals.append(v if not np.isnan(v) else 0.0)
                else:
                    vals.append(0.0)
            vals = np.array(vals)
            for i, w in enumerate([5, 10, 20, 35]):
                feat[f'{col}_w{w}'] = vals[i]
            if np.std(vals) > 1e-8:
                feat[f'{col}_trend'] = np.polyfit([5,10,20,35], vals, 1)[0]
            else:
                feat[f'{col}_trend'] = 0.0
        results.append(feat)
    
    # 4. 控制变量编码
    features = pd.DataFrame(results)
    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id')
    features = pd.concat([features, pd.get_dummies(features['control_type'], prefix='ctrl')], axis=1)
    features = features.drop(columns=['control_type'])
    
    # 5. 特征数量控制
    all_cols = [c for c in features.columns if c not in ['batch_id']]
    # 只保留前 50 个特征（保证 45 batch 下不过程）
    keep = ['batch_id'] + all_cols[:50]
    
    # 加回 sample_id
    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features[keep].merge(sample_ids, on='batch_id')
    
    print(f"  v1: {len(features.columns) - 2} features")
    return features
```

---

## 第 2 步：验证基线

```bash
python methodology/02_robust_evaluator.py --strategy v1_baseline
```

必须看到：
- [x] 分层 CV MAE < 999
- [x] 预测稳定性报告
- [x] 嵌套 CV 结果

---

## 第 3 步：迭代

每轮迭代执行技术审查的"快速审查"清单：

```bash
# 快速审查
# 1.1 数据管线
python -c "from strategies.v2_xxx import extract_features; extract_features(pd.read_csv('data/train_series.csv'))"

# 2.2 CV 策略
python methodology/02_robust_evaluator.py --strategy v2_xxx

# 2.4 统计验证（仅当声称"改进"时）
python methodology/02_robust_evaluator.py --compare v2_xxx v1_baseline
```

**只有满足四条才声称"改进"**：
- p < 0.05
- Cohen's d > 0.5
- Bootstrap CI 不含 0
- 胜率 > 70%

---

## 第 4 步：提交

```bash
python methodology/02_robust_evaluator.py --submit vX_final
```

提交前跑完整技术审查。必须全部通过。

---

## 禁止事项清单

| 禁止 | 原因 | 替代方案 |
|------|------|---------|
| Optuna/GridSearch 调参 | 过拟合 fold split | 固定保守参数 |
| 标准 GroupKFold | fold 不均衡 | 分层 CV |
| 单 seed 评估 | 无法量化方差 | 30 seed |
| 特征数 > 样本数/3 | 过拟合 | 精简特征 |
| 使用 tuned params | 来源不可靠 | 只用默认参数 |
| 在 >100 特征上做 importance | 全部噪声 | <60 特征时再做 |
| 单模型提交 | 方差大 | 10-seed 集成 |
| 相信 CV 绝对值 | 系统偏差 0.3-0.5 | 只看相对排名 |
