"""Tune CatBoost on v28's 67 features for comparison with LightGBM."""
import sys
import json
import numpy as np
import pandas as pd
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

train_series = pd.read_csv(DATA_DIR / "train_series.csv")
train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")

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
    # CatBoost params optimized for small data
    params = {
        'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.20, log=True),
        'depth': trial.suggest_int('depth', 3, 8),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 0.1, 10.0, log=True),
        'random_strength': trial.suggest_float('random_strength', 0.5, 5.0),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 2.0),
        'border_count': trial.suggest_int('border_count', 32, 255),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 1, 10),
        'iterations': trial.suggest_int('iterations', 300, 2000),
        'eval_metric': 'MAE',
        'loss_function': 'MAE',
        'random_seed': SEED,
        'verbose': False,
        'allow_writing_files': False,
        'thread_count': 1,
    }

    fold_maes = []
    for tr, va in fold_indices:
        model = CatBoostRegressor(**params)
        model.fit(X_arr[tr], y[tr],
                  eval_set=[(X_arr[va], y[va])],
                  early_stopping_rounds=50,
                  verbose=False)
        preds = model.predict(X_arr[va])
        fold_maes.append(mean_absolute_error(y[va], preds))

    return np.mean(fold_maes)


# Check CatBoost availability
try:
    from catboost import CatBoostRegressor
    print("CatBoost available, starting tuning...")
except ImportError:
    print("CatBoost not installed. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'catboost', '-q'])
    from catboost import CatBoostRegressor
    print("Installed. Starting tuning...")

study = optuna.create_study(
    direction='minimize',
    sampler=optuna.samplers.TPESampler(seed=SEED),
)

print(f"Starting 60 trials for CatBoost...")
study.optimize(objective, n_trials=60, show_progress_bar=True)

best = study.best_params
best['eval_metric'] = 'MAE'
best['loss_function'] = 'MAE'
best['random_seed'] = SEED
best['verbose'] = False
best['allow_writing_files'] = False

result = {
    'strategy': 'claude_v28_lean70_catboost',
    'best_mae': float(study.best_value),
    'best_trial': study.best_trial.number,
    'model': 'CatBoost',
    'params': {k: (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v) for k, v in best.items()},
}

out_path = BEST_PARAMS_DIR / "claude_v28_lean70_catboost.json"
json.dump(result, open(out_path, 'w'), indent=2)

print(f"\nCatBoost Best MAE: {study.best_value:.4f}")
print(f"Best trial: {study.best_trial.number}")
print(f"Key: lr={best['learning_rate']:.4f}, depth={best['depth']}, iter={best['iterations']}, l2={best['l2_leaf_reg']:.4f}")
print(f"Saved to: {out_path}")
