"""Tune v28 with Huber loss + alpha parameter for outlier robustness."""
import sys
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
import importlib.util
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "kaggle_upload"
BEST_PARAMS_DIR = ROOT / "runs" / "best_params"
LEAKAGE_COLS = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
N_FOLDS = 5
SEED = 42

# Load data
train_series = pd.read_csv(DATA_DIR / "train_series.csv")
train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")

# Load v28 strategy
path = ROOT / "strategies" / "claude_v28_lean70.py"
spec = importlib.util.spec_from_file_location('v28', path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

feats = mod.extract_features(train_series)
data = feats.merge(train_labels, on='sample_id', how='inner')
y = data['target_stable_mean'].values
drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
X = data.drop(columns=[c for c in drop if c in data.columns])
X = X.drop(columns=[c for c in LEAKAGE_COLS if c in X.columns], errors='ignore')
groups = data['batch_id'].values

# Target encoding
for cc in [c for c in X.columns if c.startswith('ctrl_')]:
    if X[cc].nunique() <= 1:
        continue
    gkf_enc = GroupKFold(n_splits=N_FOLDS)
    enc = np.zeros(len(X))
    for tr, va in gkf_enc.split(X, y, groups):
        tr_means = pd.Series(y[tr]).groupby(X.iloc[tr][cc].values).mean()
        enc[va] = X.iloc[va][cc].map(tr_means).fillna(np.mean(y))
    X[f'{cc}_target_enc'] = enc

X_arr = X.values
n_features = X_arr.shape[1]
print(f"Features: {n_features}, Samples: {len(y)}")

gkf = GroupKFold(n_splits=N_FOLDS)
fold_indices = list(gkf.split(X_arr, y, groups))

def objective(trial):
    objective_type = trial.suggest_categorical('objective', ['huber', 'regression_l1'])
    params = {
        'objective': objective_type,
        'metric': 'mae',
        'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.20, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 15, 80),
        'max_depth': trial.suggest_int('max_depth', 4, 10),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 30),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 2, 10),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 0.9),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 0.95),
        'bagging_freq': trial.suggest_int('bagging_freq', 1, 5),
        'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 0.001, log=True),
        'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 0.01, log=True),
        'n_estimators': trial.suggest_int('n_estimators', 500, 2000),
        'verbose': -1,
        'random_state': SEED,
        'deterministic': True,
        'n_jobs': 1,
    }

    if objective_type == 'huber':
        params['alpha'] = trial.suggest_float('alpha', 0.7, 0.99)

    fold_maes = []
    for tr, va in fold_indices:
        model = lgb.LGBMRegressor(**params)
        model.fit(X_arr[tr], y[tr],
                  eval_set=[(X_arr[va], y[va])],
                  callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
        preds = model.predict(X_arr[va])
        fold_maes.append(mean_absolute_error(y[va], preds))

    return np.mean(fold_maes)

study = optuna.create_study(
    direction='minimize',
    sampler=optuna.samplers.TPESampler(seed=SEED),
)

print(f"Starting 80 trials with Huber+L1 objective search...")
study.optimize(objective, n_trials=80, show_progress_bar=True)

best = study.best_params
best['metric'] = 'mae'
best['verbose'] = -1
best['random_state'] = SEED

result = {
    'strategy': 'claude_v28_lean70',
    'best_mae': float(study.best_value),
    'best_trial': study.best_trial.number,
    'params': best,
}

out_path = BEST_PARAMS_DIR / "claude_v28_lean70.json"
# Back up the existing params
backup_path = BEST_PARAMS_DIR / "claude_v28_lean70_l1.json"
if out_path.exists():
    import shutil
    shutil.copy(out_path, backup_path)
    print(f"Backed up existing params to {backup_path}")

json.dump(result, open(out_path, 'w'), indent=2)
print(f"\nBest MAE: {study.best_value:.4f}")
print(f"Objective: {best.get('objective')}")
if 'alpha' in best:
    print(f"Alpha: {best['alpha']:.4f}")
print(f"Key params: lr={best['learning_rate']:.4f}, leaves={best['num_leaves']}, n_est={best['n_estimators']}")
