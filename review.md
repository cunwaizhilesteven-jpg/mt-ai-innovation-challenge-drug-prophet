Drug Prophet Phase II — 系统化提升 MAE
Context
当前项目（mt-ai-innovation-challenge-drug-prophet）经过 ~70 轮策略迭代，最佳 MAE 收敛在 4.01-4.06（v29/v49/v50），统计上已无法区分。瓶颈不在模型调参，而在特征表示——45 个批次的样本量限制使得仅靠堆特征或调参无法突破。

methodology/ 目录沉淀了完整的经验教训：分层 CV、30+ 种子验证、统计检验、禁止 Optuna、特征数 <= 55 等。新项目将严格遵循这些方法论，用共享库架构（lib/）替代原来的复制粘贴式策略开发，系统化探索尚未尝试的方向。

核心设计原则：methodology/ 中的规则不是"建议"，而是在代码中强制执行的硬约束。任何违反都会抛异常终止。

项目结构
drug-prophet-phase2/
├── config.py                         # 保守 LGBM 参数 + 导入时自检断言
├── train.py                          # 快捷训练入口: python train.py v01
├── predict.py                        # 快捷预测入口: python predict.py v01
├── README.md
├── requirements.txt
│
├── data/                             # 从 kaggle_upload/ 复制
│   ├── train_series.csv
│   ├── train_labels.csv
│   ├── test_series.csv
│   └── sample_submission.csv
│
├── methodology/
│   ├── 01_mae_reliability_criteria.md
│   ├── 02_robust_evaluator.py        # 唯一评估入口（调用 lib/gates.py + lib/tracker.py）
│   ├── 03_strategy_catalog.md
│   ├── 04_phase_tracker.md           # lib/tracker.py 自动写入
│   └── 05_verification_gates.py      # Gate 框架说明（实现体在 lib/gates.py）
│
├── strategies/                       # 每个策略 ~30 行，只声明新特征组
│   ├── v01_baseline.py
│   ├── v02_control_interactions.py
│   ├── v03_offline_features.py
│   └── ...
│
├── lib/
│   ├── __init__.py                   # 导出所有公共 API
│   ├── constants.py                  # TOP_50_VARS / TOP_15_VARS / WINDOWS / RAMAN_BANDS / V10_RANKING
│   ├── constraints.py                # FeatureBudget（两阶段：reserve + commit）+ StrategyBase + require_multi_seed
│   ├── validate.py                   # 数据列名校验 + 批次检查 + 泄露检测 + 窗口检查
│   ├── gates.py                      # Gate 0-4，统一签名 (passed: bool, message: str)
│   ├── tracker.py                    # PhaseTracker 自动日志
│   ├── base_features.py              # window_aggregate / pivot_and_trend / ctrl_encode
│   ├── temporal.py                   # window_derivatives / peak_position / cumulative_integral
│   ├── raman.py                      # band_aggregate / spectral_slope
│   ├── interactions.py               # ctrl_interactions / pairwise_product
│   ├── ratios.py                     # process_ratios / metabolic_ratios
│   └── offline.py                    # offline_aggregate / offline_fill_forward（稀疏离线测量）
│
└── runs/                             # 自动创建
    ├── robust_ranking.json
    ├── models/                       # train.py 保存的模型
    └── submissions/
lib/ 模块 API 规范
数据格式约定（所有模块必须遵守）
所有 lib 模块函数返回两种格式之一，在函数签名后标注：

格式	DataFrame 结构	合并方式	示例模块
WINDOW_LEVEL	(batch_id, window_pct, feature_cols...)	需调用 pivot_and_trend() 转为 BATCH_LEVEL	window_aggregate, window_slope, band_aggregate, process_ratios, offline_aggregate
BATCH_LEVEL	(batch_id, feature_cols...)	直接 pd.concat([df1, df2], axis=1) 按 batch_id 对齐	ctrl_encode, pivot_and_trend 的输出
规则：

特征生成函数返回 WINDOW_LEVEL（保留窗口维度，让调用方统一 pivot）
编码函数返回 BATCH_LEVEL（ctrl_encode 不涉及窗口）
策略负责把所有 WINDOW_LEVEL 的输出 concat 后，一次性调用 pivot_and_trend()
# 策略中的标准合并流程：
window_dfs = []
batch_dfs = []

# WINDOW_LEVEL 输出 -> 堆叠
agg = window_aggregate(df, TOP_50_VARS)           # WINDOW_LEVEL
window_dfs.append(agg)

ratios = process_ratios(df)                        # WINDOW_LEVEL
window_dfs.append(ratios)

# BATCH_LEVEL 输出 -> 暂存
ctrl = ctrl_encode(df)                             # BATCH_LEVEL
batch_dfs.append(ctrl)

# 统一 pivot
all_window = pd.concat(window_dfs, axis=1)         # 按 (batch_id, window_pct) 对齐
base = pivot_and_trend(df, all_window.columns.tolist())  # WINDOW_LEVEL -> BATCH_LEVEL

# 合并
return pd.concat([base] + batch_dfs, axis=1)
lib/constants.py — 共享常量（从旧项目提取）
# 从旧项目 runs/feature_ranking_10fold.json 提取，不重新生成
# 来源: mt-ai-innovation-challenge-drug-prophet/runs/feature_ranking_10fold.json
WINDOWS = [5, 10, 20, 35]

# v10 排名前 50 的过程变量名（原始列名，如 "Aeration_RPM", "DO2_percent" 等）
TOP_50_VARS: list[str] = [...]   # 从 feature_ranking_10fold.json 提取

# v10 排名前 15 的过程变量（用于交互特征，控制特征预算）
TOP_15_VARS: list[str] = TOP_50_VARS[:15]

# Raman 波段定义
RAMAN_BANDS = {
    "low":  list(range(0, 20)),    # spc_001 - spc_020: 基线/宽峰
    "mid":  list(range(20, 40)),   # spc_021 - spc_040: 特征化学信号
    "high": list(range(40, 64)),   # spc_041 - spc_064: 细微结构/噪声
}
来源: 旧项目 runs/feature_ranking_10fold.json → 提取排名前 50 的变量名写入此文件。不重新生成，避免排名受新种子影响。

对应文件: 03_strategy_catalog.md（v10 排名）、04_supplement.md（已知漏洞：循环特征排名）

lib/constraints.py — 特征预算追踪器（两阶段）
class FeatureBudget:
    """全局单例。两阶段 API：reserve(n) 预估 -> commit(columns) 确认最终列名"""
    MAX_FEATURES = 55

    def __init__(self):
        self._reserved = 0
        self._confirmed: dict[str, list[str]] = {}   # module -> final column names
        self._phase = "idle"

    def reserve(self, module: str, n: int):
        """阶段1：预估特征数量。在 pivot 前调用，只检查上限，不记录列名。"""
        if self._reserved + n > self.MAX_FEATURES:
            raise RuntimeError(f"特征预算超限！预留 {self._reserved + n} > {self.MAX_FEATURES}")
        self._reserved += n

    def commit(self, module: str, columns: list[str]):
        """阶段2：确认最终列名。在 pivot+trend 后调用，替换预估。"""
        self._confirmed[module] = columns
        self._phase = "committed"

    def final_count(self) -> int:
        return sum(len(v) for v in self._confirmed.values())

    def final_columns(self) -> list[str]:
        result = []
        for cols in self._confirmed.values():
            result.extend(cols)
        return result

    def reset(self):
        self._reserved = 0
        self._confirmed = {}
        self._phase = "idle"

_budget = FeatureBudget()


class StrategyBase:
    """所有策略文件必须继承，强制声明 budget"""
    budget: int  # 子类必须声明，且 <= 55

    def __init_subclass__(cls):
        if not hasattr(cls, "budget") or cls.budget > _budget.MAX_FEATURES:
            raise TypeError(f"{cls.__name__} 必须声明 budget <= {_budget.MAX_FEATURES}")


def require_multi_seed(n_seeds: int):
    if n_seeds < 30:
        raise ValueError(f"单种子评估已禁止！需要 >= 30 个种子")
对应文件: 03_strategy_catalog.md + 05_corrected_audit.md

lib/validate.py — 数据验证模块
def validate_columns(df: pd.DataFrame, expected_path: str = "data/train_series.csv") -> tuple[bool, str]:
    """检查输入列名是否与期望一致（含 37 过程变量 + 64 Raman PC + 元数据列）"""
    ...

def validate_batch_ids(df: pd.DataFrame) -> tuple[bool, str]:
    """检查 batch_id 是否恰好 45 个"""
    ...

def check_leakage_columns(feature_df: pd.DataFrame) -> tuple[bool, str]:
    """检查特征 DataFrame 中无 target_stable_mean, sample_id, REFERENCE 列"""
    ...

def validate_windows(df: pd.DataFrame) -> tuple[bool, str]:
    """检查 window 列包含 [5, 10, 20, 35]"""
    ...

def validate_all(df: pd.DataFrame) -> tuple[bool, str]:
    """串联以上四项，任一失败返回 (False, 汇总信息)"""
    ...
所有函数统一返回 (passed: bool, message: str)。在 extract_features() 被调用前执行。

对应文件: 06_technical_review_framework.md + 07_new_project_checklist.md

lib/gates.py — 门禁函数（统一签名）
# 所有 Gate 函数统一签名: (*args) -> (passed: bool, message: str)

def gate_0_config() -> tuple[bool, str]:
    """检查: Optuna 未导入、参数未修改、CV_METHOD='stratified'"""
    ...

def gate_1_sanity(features: pd.DataFrame, labels: pd.Series) -> tuple[bool, str]:
    """检查: 特征数[30,55]、无NaN/Inf、无泄露列、45批次、5折每折>=3低产批次"""
    ...

def gate_2_significance(mae_a: list[float], mae_b: list[float]) -> tuple[bool, str]:
    """检查: 配对t检验p<0.05 AND Cohen's d>0.5 AND Bootstrap CI不包含0 AND 胜率>70%
    返回: (True, "4/4 PASS | p=0.003 d=0.72 CI=[-0.18,-0.04] win=83%") 或
          (False, "2/4 FAIL | p=0.17 d=0.21 CI=[-0.09,+0.03] win=58%")"""
    ...

def gate_3_robustness(results: dict) -> tuple[bool, str]:
    """检查: 30种子std<0.10、嵌套CV差距<0.3、折间MAE范围<均值25%
    嵌套CV差距>=0.3 -> False; 其余为警告级别但仍返回True（带warning信息）"""
    ...

def gate_4_deployment(predictions: np.ndarray, train_labels: pd.Series) -> tuple[bool, str]:
    """检查: 预测范围/训练范围>0.2(硬)、>0.3(软)、每样本std<1.0、格式正确"""
    ...
统一返回 (passed: bool, message: str)，禁止混合异常类型。evaluator 根据返回值决定是否继续。

对应文件: 01_mae_reliability_criteria.md + 06_technical_review_framework.md

lib/tracker.py — 自动实验日志
class PhaseTracker:
    """追加日志到 methodology/04_phase_tracker.md"""

    @staticmethod
    def log_eval(strategy: str, mae_mean: float, mae_std: float,
                 n_features: int, gate3: tuple[bool, str]):
        """evaluate_multi_seed() 完成后自动调用"""
        ...

    @staticmethod
    def log_compare(s1: str, s2: str, mae1: float, mae2: float,
                    gate2: tuple[bool, str]):
        """compare_two() 完成后自动调用"""
        ...

# 输出格式:
# ## 2026-05-22 14:30 | v02 vs v01 | MAE: 3.95 vs 4.06 | d=-0.11 | Gate2: PASS (4/4 p=0.003 d=0.72 CI=[-0.18,-0.04] win=83%) | 特征: 50
对应文件: 04_supplement.md（已知漏洞：试过但忘了结果）

lib/base_features.py — 通用特征（基线核心）
def window_aggregate(df: pd.DataFrame, variables: list[str],
                     windows: list[int] = [5, 10, 20, 35],
                     agg_funcs: list[str] = ["mean", "last"]
                     ) -> pd.DataFrame:
    """对每个变量在每个窗口内计算聚合值。
    全局 Raman 特征在此一并处理：raman_slope、raman_curvature、raman_energy
    作为 process 变量对待，对 spc_ 列自动计算。
    Return: WINDOW_LEVEL DataFrame (batch_id, window_pct, {var}_{func}_w{window}...)
    内部调用 _budget.reserve("base", n_vars * n_windows * n_funcs)
    """
    ...

def pivot_and_trend(window_df: pd.DataFrame,
                    windows: list[int] = [5, 10, 20, 35]
                    ) -> pd.DataFrame:
    """将 WINDOW_LEVEL DataFrame pivot 成 BATCH_LEVEL 宽表 + 跨窗口趋势特征。
    自动识别 feature 列 = 所有非 batch_id/window_pct 的列。
    pivot: {feat}_w5, {feat}_w10, {feat}_w20, {feat}_w35
    trend: 跨 4 窗口的线性斜率 (polyfit degree=1)
    max_change: 相邻窗口最大变化幅度
    early_late_diff: w35 - w5 差值
    Return: BATCH_LEVEL DataFrame (batch_id, {feat}_w5, ... {feat}_trend, ...)
    内部调用 _budget.commit("pivot", final_columns) —— 覆盖所有 WINDOW_LEVEL 模块的 reserve
    """
    ...

def ctrl_encode(df: pd.DataFrame) -> pd.DataFrame:
    """ctrl_type 哑变量编码 -> [ctrl_recipe, ctrl_operator, ctrl_apc]
    Return: BATCH_LEVEL DataFrame (batch_id, ctrl_recipe, ctrl_operator, ctrl_apc)
    """
    ...
策略内调用方式:

from lib.constants import TOP_50_VARS
from lib.base_features import window_aggregate, pivot_and_trend, ctrl_encode
from lib.constraints import _budget

_budget.reset()
# WINDOW_LEVEL 输出 -> 堆叠后统一 pivot
agg = window_aggregate(df, TOP_50_VARS)              # WINDOW_LEVEL
features = pivot_and_trend(agg)                       # BATCH_LEVEL（自动识别 feature 列）
# BATCH_LEVEL 输出 -> 直接 concat
features = pd.concat([features, ctrl_encode(df)], axis=1)
# _budget.final_count() 此时返回最终列数
lib/temporal.py — 时序特征生成器
所有函数返回 WINDOW_LEVEL DataFrame (batch_id, window_pct, {var}_{stat}_w{window})。

def window_slope(df: pd.DataFrame, variables: list[str],
                 windows: list[int] = [5, 10, 20, 35]) -> pd.DataFrame:
    """窗口内线性斜率（polyfit degree=1 系数）。WINDOW_LEVEL"""
    ...

def window_curvature(df: pd.DataFrame, variables: list[str],
                     windows: list[int] = [5, 10, 20, 35]) -> pd.DataFrame:
    """窗口内曲率（polyfit degree=2 二次项系数）。WINDOW_LEVEL"""
    ...

def peak_position(df: pd.DataFrame, variables: list[str],
                  windows: list[int] = [5, 10, 20, 35]) -> pd.DataFrame:
    """峰值在窗口内的归一化位置 (0=起点, 1=终点)。WINDOW_LEVEL"""
    ...

def cumulative_integral(df: pd.DataFrame, variables: list[str],
                        windows: list[int] = [5, 10, 20, 35]) -> pd.DataFrame:
    """窗口内累积积分（trapz）。WINDOW_LEVEL"""
    ...

def first_last_diff(df: pd.DataFrame, variables: list[str],
                    windows: list[int] = [5, 10, 20, 35]) -> pd.DataFrame:
    """窗口内首尾值差值（净变化）。WINDOW_LEVEL"""
    ...
lib/raman.py — 拉曼光谱特征（波段级）
Raman 特征分两层，互不冲突：

层级	负责模块	内容	何时引入
全局 Raman	base_features.window_aggregate()	对所有 64 个 spc_ 列计算 mean/slope/curvature/energy，作为 process 变量处理	v01 基线自带
波段级 Raman	raman.py	按 3 个光谱波段分组聚合（mean/std/skew）+ 波段内光谱斜率	v05 新增，叠加在全局特征之上
波段定义从 lib/constants.py 导入：

# lib/constants.py
RAMAN_BANDS = {
    "low":  list(range(0, 20)),    # spc_001 - spc_020: 基线/宽峰
    "mid":  list(range(20, 40)),   # spc_021 - spc_040: 特征化学信号
    "high": list(range(40, 64)),   # spc_041 - spc_064: 细微结构/噪声
}
波段级函数（全部返回 WINDOW_LEVEL）：

def band_aggregate(df: pd.DataFrame,
                   bands: dict[str, list[int]] = RAMAN_BANDS,
                   windows: list[int] = [5, 10, 20, 35]
                   ) -> pd.DataFrame:
    """每波段每窗口计算 [mean, std, skew]。WINDOW_LEVEL"""
    ...

def spectral_slope(df: pd.DataFrame,
                   bands: dict[str, list[int]] = RAMAN_BANDS,
                   windows: list[int] = [5, 10, 20, 35]
                   ) -> pd.DataFrame:
    """每波段内 PC 编号 vs 值的线性斜率。WINDOW_LEVEL"""
    ...
lib/interactions.py — 交互特征
所有函数返回 WINDOW_LEVEL DataFrame。

def ctrl_interactions(df: pd.DataFrame, variables: list[str],
                      ctrl_col: str = "ctrl_type"
                      ) -> pd.DataFrame:
    """ctrl_type 哑变量 x 每个过程变量（按窗口）。WINDOW_LEVEL
    列名: {var}_x_{ctrl}_w{window}
    """
    ...

def pairwise_product(df: pd.DataFrame, variables: list[str]
                     ) -> pd.DataFrame:
    """top 变量两两乘积（按窗口）。WINDOW_LEVEL"""
    ...
lib/ratios.py — 物理比值特征
返回 WINDOW_LEVEL DataFrame。

def process_ratios(df: pd.DataFrame,
                   windows: list[int] = [5, 10, 20, 35]
                   ) -> pd.DataFrame:
    """工艺变量比值: feed_base_ratio, our_per_do, our_per_aeration, sugar_per_do。
    返回 WINDOW_LEVEL，列名 {ratio_name}_w{window}
    """
    ...

def metabolic_ratios(df: pd.DataFrame,
                     windows: list[int] = [5, 10, 20, 35]
                     ) -> pd.DataFrame:
    """代谢比值: CER/OUR 等（已知效果有限，单独抽出便于关闭）。WINDOW_LEVEL"""
    ...
lib/offline.py — 离线测量特征
返回 WINDOW_LEVEL DataFrame。

# 离线测量列名（在原始数据中标记为 REFERENCE，需显式提取）
OFFLINE_VARS = [
    "Offline.Biomass.concentratio.X_offline.X.g.L...1...",
    "PAA.concentration.offline.PAA_offline.PAA..g.L...1...",
    "NH_3.concentration.off.line.NH3_offline.NH3..g.L...1...",
    "Viscosity.Viscosity_offline.centPoise",
]

def offline_aggregate(df: pd.DataFrame,
                      variables: list[str] = OFFLINE_VARS,
                      windows: list[int] = [5, 10, 20, 35]
                      ) -> pd.DataFrame:
    """每窗口内离线测量的均值（忽略 NaN）+ 缺失指示器。WINDOW_LEVEL
    列名: {var}_offline_mean_w{window}, {var}_offline_missing_w{window}
    """
    ...

def offline_fill_forward(df: pd.DataFrame,
                         variables: list[str] = OFFLINE_VARS
                         ) -> pd.DataFrame:
    """跨窗口前向填充：用前一窗口的值填充当前窗口缺失值。WINDOW_LEVEL
    列名: {var}_offline_ffill_w{window}
    """
    ...
02_robust_evaluator.py — 补充函数
旧项目评估器缺少三个关键函数，新项目须补充：

# === 新增函数 ===

def train_strategy(name: str):
    """全量训练（非 CV）并保存模型 + target encoding 映射。
    1. 加载策略 extract_features()
    2. add_target_encoding_full(features, labels) → 全量编码
    3. 保存 encoding_map → runs/models/{name}_encoding.json
    4. 全量数据（45批次全部）训练 LGBM
    5. 保存模型 → runs/models/{name}.txt
    6. 输出: "v01 训练完成，模型已保存到 runs/models/v01.txt"
    """
    ...

def predict_strategy(name: str) -> np.ndarray:
    """加载模型 + encoding 映射并预测测试集。
    1. 加载模型 runs/models/{name}.txt
    2. 加载编码 runs/models/{name}_encoding.json
    3. 加载 test_series.csv，运行策略 extract_features()
    4. add_target_encoding_predict(features, encoding_map)
    5. 预测并写入 runs/submissions/{name}.csv
    6. 返回预测数组
    """
    ...

def rank_all():
    """批量评估 strategies/ 下所有策略并排名。
    1. discover_strategies() 发现所有策略
    2. 逐个 evaluate_multi_seed(n_seeds=30)
    3. 每个策略先跑 Gate 1，通过才进入 CV
    4. 按 MAE 均值排名，输出表格:
       Rank | Strategy | MAE | Std | 特征数 | Gate3
       1    | v02      | 3.95|0.06 | 50    | PASS
       2    | v01      | 4.06|0.07 | 52    | PASS
       ...
    5. 写入 runs/robust_ranking.json
    """
    ...
CLI 完整接口:

python -m methodology.robust_evaluator --strategy v01     # 单策略评估
python -m methodology.robust_evaluator --compare v01 v02  # 头对头统计检验
python -m methodology.robust_evaluator --rank              # 批量排名所有策略
python -m methodology.robust_evaluator --submit v02        # 生成提交文件
python train.py v01                                        # 快捷全量训练
python predict.py v01                                      # 快捷预测测试集
Target Encoding 规范（评估器负责，策略不感知）
Target encoding 是模型训练的一部分，不在策略的 extract_features() 中。策略只返回纯特征（无目标泄露）。评估器在训练前自动添加。

三种模式
模式	函数	编码方式	使用场景
CV	add_target_encoding_cv(features, labels, folds)	OOF：每折用其他折的 ctrl_type 均值编码	evaluate_multi_seed()
全量训练	add_target_encoding_full(features, labels)	全局：45 批次全量按 ctrl_type 分组取均值	train_strategy()
预测	add_target_encoding_predict(features, saved_encoding)	映射：用训练时保存的编码字典映射到测试集	predict_strategy()
编码特征（3 列）
对 target_stable_mean 按 ctrl_type（recipe/operator/apc）分组取均值，生成 target_enc_recipe, target_enc_operator, target_enc_apc。

train_strategy 保存编码
def train_strategy(name: str):
    features = extract_features(df)
    features, encoding_map = add_target_encoding_full(features, labels)
    # encoding_map = {"recipe": 19.5, "operator": 22.1, "apc": 28.2}
    model = lgb.train(params, lgb.Dataset(features, labels))
    model.save_model(f"runs/models/{name}.txt")
    # 同时保存 encoding_map（JSON）
    with open(f"runs/models/{name}_encoding.json", "w") as f:
        json.dump(encoding_map, f)
predict_strategy 加载编码
def predict_strategy(name: str):
    model = lgb.Booster(model_file=f"runs/models/{name}.txt")
    with open(f"runs/models/{name}_encoding.json") as f:
        encoding_map = json.load(f)
    features = extract_features(test_df)
    features = add_target_encoding_predict(features, encoding_map)
    pred = model.predict(features)
window_aggregate 内部逻辑
def window_aggregate(df, variables, windows=[5,10,20,35], agg_funcs=["mean","last"]):
    """
    对原始时间序列按 (batch_id, window_pct) 分组聚合。
    每个 (batch_id, window_pct) 输出一行。

    过程变量（Aeration、DO2、Sugar 等）:
      - 窗口内所有时间步的 mean() 和 last()

    Raman 全局特征（spc_001 ~ spc_064）:
      - 对每行（每个时间点）的 64 个 spc 值做 polyfit -> slope（光谱斜率）
      - 对每行做 polyfit degree=2 -> curvature（光谱曲率）
      - 对每行做 sum(|pc|) -> energy（光谱能量）
      - 然后在窗口内取 mean
      - 生成 raman_slope_w{window}, raman_curvature_w{window}, raman_energy_w{window}

    Return: WINDOW_LEVEL DataFrame
      (batch_id, window_pct, {var}_mean_w{window}, {var}_last_w{window},
       raman_slope_w{window}, raman_curvature_w{window}, raman_energy_w{window})
    """
模型保存/加载约定
项目	约定
保存格式	LightGBM 原生 booster_.save_model() → .txt 文件
保存路径	runs/models/{strategy_name}.txt
编码文件	runs/models/{strategy_name}_encoding.json（target encoding 映射表）
加载方式	lgb.Booster(model_file=f"runs/models/{name}.txt")
不用的格式	pickle（不安全、版本耦合）；joblib（引入额外依赖）
策略文件标准写法
# strategies/v02_control_interactions.py
import pandas as pd
from lib.constants import TOP_50_VARS, TOP_15_VARS
from lib.constraints import StrategyBase, _budget
from lib.validate import validate_all
from lib.base_features import window_aggregate, pivot_and_trend, ctrl_encode
from lib.ratios import process_ratios
from lib.interactions import ctrl_interactions

class Strategy(StrategyBase):
    budget = 52  # 必须声明，<= 55

def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    ok, msg = validate_all(df)
    if not ok:
        raise ValueError(f"数据验证失败: {msg}")

    _budget.reset()

    window_dfs = []   # WINDOW_LEVEL 输出
    batch_dfs = []    # BATCH_LEVEL 输出

    # 1. 基线特征（常量 TOP_50_VARS 来自旧项目 feature_ranking_10fold.json）
    agg = window_aggregate(df, TOP_50_VARS)               # WINDOW_LEVEL
    window_dfs.append(agg)

    # 2. 控制类型编码
    ctrl = ctrl_encode(df)                                # BATCH_LEVEL
    batch_dfs.append(ctrl)

    # 3. 物理比值
    ratios = process_ratios(df)                           # WINDOW_LEVEL
    window_dfs.append(ratios)

    # 4. 新特征：控制类型交互
    interactions = ctrl_interactions(df, TOP_15_VARS)      # WINDOW_LEVEL
    window_dfs.append(interactions)

    # 统一 pivot 所有 WINDOW_LEVEL 特征
    all_window = pd.concat(window_dfs, axis=1)
    base = pivot_and_trend(all_window)                     # BATCH_LEVEL（自动识别 feature 列）

    return pd.concat([base] + batch_dfs, axis=1)
train.py / predict.py（薄封装）
# train.py —— 全量训练 + 保存模型
# 用法: python train.py v01
import sys
from methodology.robust_evaluator import train_strategy
train_strategy(sys.argv[1])
# -> 训练完成，模型保存到 runs/models/v01.txt

# predict.py —— 加载模型 + 预测测试集
# 用法: python predict.py v01
import sys
from methodology.robust_evaluator import predict_strategy
pred = predict_strategy(sys.argv[1])
# -> 预测完成，结果写入 runs/submissions/v01.csv
运行时执行链（完整版）
# === 日常训练 ===
python train.py v02
  -> import config          -> Gate 0: Optuna检查 / 参数冻结断言
  -> import Strategy        -> StrategyBase.__init_subclass__: budget声明检查
  -> extract_features(df)
       -> validate_all(df)  -> 列名 / batch_id=45 / window=[5,10,20,35] / 无泄露
       -> _budget.reset()
       -> window_aggregate  -> _budget.reserve("base", n)
       -> process_ratios    -> _budget.reserve + commit
       -> ctrl_interactions -> _budget.reserve + commit
       -> pivot_and_trend(all_window) -> _budget.commit("pivot", final_columns)
       -> 如超限 -> RuntimeError 终止
  -> add_target_encoding_full(features, labels)  -> 全量 ctrl_type 编码
  -> 保存 encoding_map -> runs/models/v02_encoding.json
  -> 全量训练 LGBM
  -> 保存模型 -> runs/models/v02.txt

# === 日常预测 ===
python predict.py v02
  -> 加载模型 runs/models/v02.txt
  -> 加载编码 runs/models/v02_encoding.json
  -> 加载 test_series.csv
  -> extract_features(test_df)
  -> add_target_encoding_predict(features, encoding_map)
  -> 预测 + 写入 runs/submissions/v02.csv

# === 批量排名 ===
python -m methodology.robust_evaluator --rank
  -> discover_strategies() 发现所有策略
  -> 逐个 evaluate_multi_seed(n_seeds=30)
       -> require_multi_seed(30)
       -> Gate 1: sanity(features, labels) -> (bool, str)
       -> 分层 CV x 30 种子
       -> Gate 3: robustness(results) -> (bool, str)
       -> PhaseTracker.log_eval(...)
  -> 按 MAE 均值排名，输出表格
  -> 写入 runs/robust_ranking.json

# === 头对头比较 ===
python -m methodology.robust_evaluator --compare v01 v02
  -> compare_two()
       -> Gate 2: significance(mae_v01, mae_v02) -> (bool, str)
       -> PhaseTracker.log_compare(...)
       -> 输出: "PASS: 改进确认" 或 "FAIL: 无显著差异"

# === 生成提交 ===
python -m methodology.robust_evaluator --submit v02
  -> generate_submission()
       -> Gate 4: deployment(pred, labels) -> (bool, str)
       -> 预测范围 < 0.2 -> RuntimeError 终止
       -> 0.2 <= 范围 < 0.3 -> 输出警告但不阻断
       -> 写入 runs/submissions/v02.csv
门禁检查时机与违规行为
Gate	检查函数	触发时机	违规行为
Gate 0	gate_0_config()	import config	ImportError / AssertionError 终止
Gate 1	gate_1_sanity(features, labels)	evaluate_multi_seed() 入口	返回 (False, msg) → RuntimeError 终止
Gate 2	gate_2_significance(mae_a, mae_b)	compare_two() 出口	返回 (False, msg) → 拒绝标注"改进"
Gate 3	gate_3_robustness(results)	evaluate_multi_seed() 出口	嵌套 CV >= 0.3 → (False, msg) → RuntimeError；其余 → (True, warning_msg)
Gate 4	gate_4_deployment(pred, labels)	generate_submission()	范围 < 0.2 → (False, msg) → RuntimeError；范围 < 0.3 → (True, warning)
方法论文档 → 代码强制执行映射
方法论文件	核心规则	强制执行代码
01_mae_reliability_criteria.md	分层 CV / 30+种子 / 嵌套 CV / 统计检验	config.CV_METHOD="stratified"; require_multi_seed(30); gate_3_robustness(); gate_2_significance()
03_strategy_catalog.md	精简 40-55 特征、>60 特征倒退	FeatureBudget.MAX_FEATURES=55; _budget.reserve() 超限抛异常
04_supplement.md	45批次限制、已知漏洞、预测范围窄	gate_3_robustness() 嵌套CV; gate_4_deployment() 预测范围; PhaseTracker 防遗忘
05_corrected_audit.md	禁止 Optuna、禁止单种子	config.py 导入断言; require_multi_seed()
06_technical_review_framework.md	40项检查清单	validate_all() + Gate 1-4 覆盖方法论项
07_new_project_checklist.md	项目骨架、保守参数、禁止清单	config._FROZEN_PARAMS; StrategyBase 强制 budget; 目录结构模板
基线起点
v01_baseline：精确复现 v29_ultra_lean（52 特征，分层 CV MAE 4.06+-0.02）

v10 排名前 50 变量经过 window_aggregate + pivot_and_trend → ~43 列
ctrl_encode → 3 列
process_ratios → ~6 列（feed_base_ratio, our_per_do 等）
合计 52 列，Strategy.budget = 52
保守参数：lr=0.02, num_leaves=15, min_data_in_leaf=5, lambda_l1=0.5, lambda_l2=0.5, bagging_freq=3
路线图
Phase 0 — 基线验证
策略	描述	预算	新特征
v01	复现 v29 基线，建立完整评估管线	52	0（纯基线）
验证: 分层 CV MAE = 4.06+-0.02，嵌套 CV 差距 < 0.3，Gate 1-4 全部通过

Phase 1 — 高优先级（预期 0.05-0.15 MAE）
策略	描述	预算	新特征组
v02	ctrl_type × 过程变量交互	50	ctrl_interactions(df, TOP_15_VARS)
v03	离线测量特征（生物量/PAA/氨/粘度）	52	新的 lib/offline.py 模块
Phase 2 — 深度特征工程（预期 0.03-0.15 MAE）
策略	描述	预算	新特征组
v04	窗口内时序动态	55	window_slope + window_curvature + peak_position + cumulative_integral + first_last_diff
v05	Raman 光谱波段选择	52	band_aggregate + spectral_slope
v06	低产批次专项二阶段模型	-	模型结构变化，非特征变化
Phase 3 — 模型层面
策略	描述	目标
v07	Huber / Quantile loss	扩展预测范围
Phase 4 — 进阶
策略	描述
v08	物理约束特征
v09	异构基学习器集成
关键规则（硬约束）
禁止 Optuna — config.py 导入断言
禁止单种子 — require_multi_seed(30) 运行时检查
特征数 <= 55 — FeatureBudget.reserve() 超限抛 RuntimeError
仅 stratified CV — config.CV_METHOD = "stratified" 硬编码
改进 4/4 Gate 2 — compare_two() 不通过时拒绝标注"改进"
自动日志 — PhaseTracker 每次评估自动写入
与现有项目的关系
复制: 数据文件、02_robust_evaluator.py（更新路径）、方法论文档
不复制: 旧策略代码（用 lib/ 从零重建）
保留: 旧项目作为参考和对比基准
验证方式
Phase 0: python train.py v01 + --compare v01 v01 确认 MAE 4.06+-0.02，Gate 1-4 全通过
每个策略: --compare v01 vXX 统计检验，Gate 2 必须 4/4 PASS
提交: --submit vXX 自动运行 Gate 4
约束测试: 构造 60 特征的策略，确认 FeatureBudget.reserve() 抛 RuntimeError
与旧项目对比: 新 v01 MAE 和预测范围与旧 v29 一致