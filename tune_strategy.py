"""Hyperparameter tuning for a specific strategy using Optuna.

Usage:
    python tune_strategy.py claude_v25_lean_fusion --trials 50
"""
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
import traceback
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "kaggle_upload"
BEST_PARAMS_DIR = ROOT / "runs" / "best_params"
BEST_PARAMS_DIR.mkdir(parents=True, exist_ok=True)

LEAKAGE_COLS = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
N_FOLDS = 5
SEED = 42

def load_strategy(name):
    path = ROOT / "strategies" / f"{name}.py"
    if not path.exists():
        path = ROOT / "strategies" / f"claude_{name}.py"
    if not path.exists():
        raise FileNotFoundError(f"Strategy not found: {name}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tune_strategy(strategy_name, n_trials=50):
    print(f"\n{'='*55}")
    print(f"  Tuning: {strategy_name}")
    print(f"  Trials: {n_trials}")
    print(f"{'='*55}")

    # Load data
    train_series = pd.read_csv(DATA_DIR / "train_series.csv")
    train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")

    # Load strategy and generate features
    mod = load_strategy(strategy_name)
    feats = mod.extract_features(train_series)
    data = feats.merge(train_labels, on='sample_id', how='inner')
    y = data['target_stable_mean'].values
    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X_cols = data.drop(columns=[c for c in drop if c in data.columns])
    X_cols = X_cols.drop(columns=[c for c in LEAKAGE_COLS if c in X_cols.columns], errors='ignore')
    groups = data['batch_id'].values

    # Target encoding
    X = X_cols.copy()
    ctrl_cols = [c for c in X.columns if c.startswith('ctrl_')]
    for cc in ctrl_cols:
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
    print(f"  Features: {n_features}, Samples: {len(y)}, Batches: {len(np.unique(groups))}")

    # Pre-compute fold indices
    gkf = GroupKFold(n_splits=N_FOLDS)
    fold_indices = list(gkf.split(X_arr, y, groups))

    def objective(trial):
        params = {
            'objective': 'regression_l1',
            'metric': 'mae',
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.15, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 8, 63),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
            'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 2, 20),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 0.9),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.4, 0.9),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),
            'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 1.0, log=True),
            'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 1.0, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 300, 1500),
            'verbose': -1,
            'random_state': SEED,
            'deterministic': True,
            'n_jobs': 1,
        }

        fold_maes = []
        for tr, va in fold_indices:
            model = lgb.LGBMRegressor(**params)
            model.fit(X_arr[tr], y[tr],
                      eval_set=[(X_arr[va], y[va])],
                      callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
            preds = model.predict(X_arr[va])
            fold_maes.append(mean_absolute_error(y[va], preds))

        return np.mean(fold_maes)

    # Tune
    study = optuna.create_study(
        direction='minimize',
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
    )

    print(f"\n  Starting {n_trials} trials...")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    best_params['objective'] = 'regression_l1'
    best_params['metric'] = 'mae'
    best_params['verbose'] = -1
    best_params['random_state'] = SEED

    # Save
    result = {
        'strategy': strategy_name,
        'best_mae': float(study.best_value),
        'best_trial': study.best_trial.number,
        'params': best_params,
    }

    out_path = BEST_PARAMS_DIR / f"{strategy_name}.json"
    json.dump(result, open(out_path, 'w'), indent=2)
    print(f"\n  Best MAE: {study.best_value:.4f}")
    print(f"  Best trial: {study.best_trial.number}")
    print(f"  Saved to: {out_path}")
    print(f"  Key params: lr={best_params['learning_rate']:.4f}, "
          f"leaves={best_params['num_leaves']}, "
          f"n_est={best_params['n_estimators']}, "
          f"l1={best_params['lambda_l1']:.6f}, "
          f"l2={best_params['lambda_l2']:.6f}")

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('strategy', help='Strategy name (without .py)')
    parser.add_argument('--trials', type=int, default=50)
    args = parser.parse_args()

    tune_strategy(args.strategy, args.trials)
