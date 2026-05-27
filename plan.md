# Drug Prophet — 执行计划

## Step 1：最低可运行版本（今天出第一个 MAE）

### 需要创建的文件（7 个）

```
drug-prophet/
├── requirements.txt          # 依赖清单
├── config.py                 # 全局配置
├── strategies/
│   ├── __init__.py
│   ├── baseline_01.py        # 策略1: ~41 特征
│   ├── baseline_02.py        # 策略2: ~56 特征
│   └── baseline_03.py        # 策略3: ~72 特征
├── orchestrator.py           # 调度器（sandbox + CV + 排行榜）
└── visualize.py              # 图表（mae_trend + comparison + fold boxplot）
```

### 文件内容

#### 1. `requirements.txt`
```
lightgbm==4.5.0
xgboost==2.1.3
scikit-learn==1.5.2
pandas==2.2.3
numpy==2.1.3
matplotlib==3.9.3
```

#### 2. `config.py`
全局常量：路径、LightGBM 参数、特征上限 80、CV 折数 5、目标泄露列。

#### 3. `strategies/baseline_01.py` — 最小基线 (~41 特征)
```python
def extract_features(df):
    # 工艺变量 (25 cols): mean only → 25
    # Raman 前 12 PCs: mean → 12
    # 元数据: control_type one-hot (3) + window_pct (1) → 4
    # 返回含 sample_id, batch_id + 特征 的 DataFrame
```

#### 4. `strategies/baseline_02.py` — 标准基线 (~56 特征)
```python
def extract_features(df):
    # 工艺变量: mean + std → 50
    # Raman 前 10 PCs: mean → 10
    # 元数据: 4
    # + window_length
```

#### 5. `strategies/baseline_03.py` — 富特征基线 (~72 特征)
```python
def extract_features(df):
    # 工艺变量: mean + std + last → 75
    # Raman 前 15 PCs: mean → 15
    # 元数据: 4
    # + window_length + 5 个关键比值
    # 确保 ≤ 80 特征
```

#### 6. `orchestrator.py` — 调度器
```python
def main():
    # 1. 创建 runs/<timestamp>/ 目录
    # 2. 扫描 strategies/*.py → 发现所有 extract_features
    # 3. 加载 train_series, train_labels, test_series
    # 4. FOR EACH strategy:
    #    ├── sandbox_test(): 截断 + 加噪 + 跑特征工程 + 审计
    #    └── run_cv(): 5-Fold GroupKFold + LightGBM
    # 5. 排行榜 → runs/<run>/leaderboard.md + leaderboard.json
    # 6. 最佳策略 → runs/<run>/submission.csv
    # 7. 调用 visualize.py 出图
    # 8. 更新 runs/leaderboard.json + runs/best_mae.txt

def sandbox_test(module, df):
    # 截断 20% batch、注入 15% NaN、跑 extract_features()、
    # 检查 特征数≤80、NaN率<15%、无Inf → 返回 True/False + 原因

def run_cv(module, train_series, train_labels):
    # extract_features → merge labels → GroupKFold(5) → LightGBM → MAE
```

#### 7. `visualize.py` — 3 张图
```python
def update_trend_chart():    # runs/mae_trend.png  全局 MAE 折线
def plot_comparison():       # charts/comparison.png 策略对比柱状图
def plot_fold_detail():      # charts/fold_detail.png 逐 fold 分布
```

### 产出（跑完后）

```
runs/
├── mae_trend.png
├── leaderboard.json
├── best_mae.txt
└── 2026-05-19_14-30-00/
    ├── run_info.json
    ├── charts/
    │   ├── strategy_comparison.png
    │   └── fold_detail.png
    ├── sandbox/
    ├── cv/
    │   ├── summary.json
    │   └── per_fold/
    ├── feature_importance/
    ├── predictions/
    ├── submission.csv
    └── leaderboard.md
```

### 验收标准

```
python orchestrator.py
# 预期输出:
# [Sandbox] baseline_01: PASS (41 features)
# [Sandbox] baseline_02: PASS (56 features)
# [Sandbox] baseline_03: PASS (72 features)
#   Fold 1 MAE: X.XXXX
#   ...
# [Result] Current Best: X.XXXX (baseline_0X)
```

---

## Step 2：降低 MAE（每加一项跑一次）

| 序号 | 加什么 | 改哪个文件 | 预期效果 |
|------|--------|-----------|----------|
| 2.1 | Target Encoding | orchestrator.py | +1 特征，MAE ↓ |
| 2.2 | 数据增强 | orchestrator.py | 180→315 样本 |
| 2.3 | 多模型 Stacking | models/stacking.py + orchestrator.py | LGB+XGB+CatBoost+Ridge |
| 2.4 | 学习集成权重 | models/ensemble_weights.py | 替代简单平均 |
| 2.5 | 伪标签 | orchestrator.py | 测试集高置信度样本反哺 |

---

## Step 3：自治进化（有 API key 后）

| 序号 | 加什么 | 改哪个文件 |
|------|--------|-----------|
| 3.1 | auto_evolve.py | 机械衍生 + Claude API + 方向切换 |
| 3.2 | strategy_changelog.md | 自动追加每次策略变更记录 |
| 3.3 | Optuna 超参搜索 | models/optuna_tuner.py |
| 3.4 | LSTM 序列模型 | models/lstm.py |
| 3.5 | EDA notebooks | notebooks/ + main.py eda |
| 3.6 | finalize.py | 最终模型选择协议 |
| 3.7 | explain.py | SHAP + 消融实验 |
| 3.8 | package.py | 一键生成 submission/ 交付包 |

---

## 当前状态

- [x] plan.md（本文件）
- [ ] 7 个 Step 1 文件 → **开始写代码**
