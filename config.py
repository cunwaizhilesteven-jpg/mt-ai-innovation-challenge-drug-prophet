from pathlib import Path
import random
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "kaggle_upload"
STRATEGIES_DIR = ROOT / "strategies"
RUNS_DIR = ROOT / "runs"

# ── Sandbox ────────────────────────────────────────────────────────────
FEATURE_LIMIT = 80
MAX_NAN_RATIO = 0.15

# ── LightGBM params (shared across all strategies for fair comparison) ─
LGB_PARAMS = {
    'objective': 'regression_l1',
    'metric': 'mae',
    'learning_rate': 0.02,
    'num_leaves': 15,
    'min_data_in_leaf': 3,
    'feature_fraction': 0.7,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'lambda_l1': 0.1,
    'lambda_l2': 0.1,
    'verbose': -1,
    'n_estimators': 500,
    'random_state': 42,
}

# ── CV ─────────────────────────────────────────────────────────────────
N_FOLDS = 5
SEED = 42

# ── Ensemble ───────────────────────────────────────────────────────────
ENSEMBLE_TOP_N = 3

# ── Target leakage columns ─────────────────────────────────────────────
LEAKAGE_COLS = [
    'Offline.Penicillin.concentration.P_offline.P.g.L...1...',
    'Penicillin.concentration.P.g.L.',
]

def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
