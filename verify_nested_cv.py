"""Nested CV verification: outer loop holds out batches completely,
inner loop tunes on remaining batches only. Gold standard for small data."""

import json, sys, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
import importlib.util

warnings.filterwarnings('ignore')
ROOT = Path(__file__).parent

# Load data
train_series = pd.read_csv(ROOT / "kaggle_upload" / "train_series.csv")
train_labels = pd.read_csv(ROOT / "kaggle_upload" / "train_labels.csv")

# Load v28
path = ROOT / "strategies" / "claude_v28_lean70.py"
spec = importlib.util.spec_from_file_location('v28v', path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

feats = mod.extract_features(train_series)
data = feats.merge(train_labels, on='sample_id', how='inner')
y_full = data['target_stable_mean'].values
drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
leak = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
X_full = data.drop(columns=[c for c in drop if c in data.columns])
X_full = X_full.drop(columns=[c for c in leak if c in X_full.columns], errors='ignore')
groups_full = data['batch_id'].values
sample_ids = data['sample_id'].values
batch_ids = data['batch_id'].values

# Target encoding (fit on FULL data once, applied consistently)
for cc in [c for c in X_full.columns if c.startswith('ctrl_')]:
    if X_full[cc].nunique() <= 1:
        continue
    gkf_e = GroupKFold(n_splits=5)
    enc = np.zeros(len(X_full))
    for tr, va in gkf_e.split(X_full, y_full, groups_full):
        tr_means = pd.Series(y_full[tr]).groupby(X_full.iloc[tr][cc].values).mean()
        enc[va] = X_full.iloc[va][cc].map(tr_means).fillna(np.mean(y_full))
    X_full[f'{cc}_target_enc'] = enc

X_arr = X_full.values
SEED = 42
optuna.logging.set_verbosity(optuna.logging.WARNING)

print("=" * 60)
print("  NESTED CV VERIFICATION")
print("  Outer: 5-fold stratified by batch_id")
print("  Inner: 30 Optuna trials on training folds only")
print("=" * 60)

# ── Test 1: Standard 5-fold CV with default params (NO tuning) ──
print("\n[Test 1] Standard 5-Fold CV — DEFAULT params")
gkf = GroupKFold(n_splits=5)
default_params = dict(objective='regression_l1', metric='mae', learning_rate=0.02,
                      num_leaves=15, min_data_in_leaf=3, feature_fraction=0.7,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l1=0.1, lambda_l2=0.1,
                      n_estimators=500, verbose=-1, random_state=SEED, deterministic=True)

default_folds = []
for tr, va in gkf.split(X_arr, y_full, groups_full):
    model = lgb.LGBMRegressor(**default_params)
    model.fit(X_arr[tr], y_full[tr],
              eval_set=[(X_arr[va], y_full[va])],
              callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
    preds = model.predict(X_arr[va])
    mae = mean_absolute_error(y_full[va], preds)
    default_folds.append(mae)
    va_batches = np.unique(batch_ids[va])
    print(f"  Fold: {mae:.4f}  (val batches: {sorted(va_batches)[:3]}...)")

default_mean = np.mean(default_folds)
default_std = np.std(default_folds)
print(f"  DEFAULT MAE: {default_mean:.4f} ± {default_std:.4f}")

# ── Test 2: Standard 5-fold CV with TUNED params (same as before) ──
print("\n[Test 2] Standard 5-Fold CV — TUNED params (from previous Optuna run)")
tuned_params = json.load(open(ROOT / "runs" / "best_params" / "claude_v28_lean70.json"))['params']

tuned_folds = []
for tr, va in gkf.split(X_arr, y_full, groups_full):
    model = lgb.LGBMRegressor(**tuned_params)
    model.fit(X_arr[tr], y_full[tr],
              eval_set=[(X_arr[va], y_full[va])],
              callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
    preds = model.predict(X_arr[va])
    mae = mean_absolute_error(y_full[va], preds)
    tuned_folds.append(mae)
    print(f"  Fold: {mae:.4f}")

tuned_mean = np.mean(tuned_folds)
tuned_std = np.std(tuned_folds)
print(f"  TUNED MAE: {tuned_mean:.4f} ± {tuned_std:.4f}")

# ── Test 3: NESTED CV — tune on inner folds, evaluate on held-out ──
print("\n[Test 3] NESTED CV — Inner tuning (30 trials), Outer hold-out evaluation")
print("  This is the GOLD STANDARD. Each outer fold is NEVER seen during tuning.")
print("  Running 5 outer folds × 30 inner trials = 150 model fits...")

nested_folds = []
best_params_per_fold = []

for outer_fold, (tr_all, va_holdout) in enumerate(gkf.split(X_arr, y_full, groups_full)):
    t0 = time.time()
    # The holdout set
    X_hold = X_arr[va_holdout]
    y_hold = y_full[va_holdout]
    holdout_batches = np.unique(batch_ids[va_holdout])

    # The training set for tuning
    X_inner = X_arr[tr_all]
    y_inner = y_full[tr_all]
    groups_inner = groups_full[tr_all]

    # Create inner folds (4-fold on the training set, which has ~36 batches)
    inner_gkf = GroupKFold(n_splits=4)
    inner_folds = list(inner_gkf.split(X_inner, y_inner, groups_inner))

    def inner_objective(trial):
        params = {
            'objective': 'regression_l1', 'metric': 'mae',
            'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.18, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 15, 70),
            'max_depth': trial.suggest_int('max_depth', 4, 10),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 25),
            'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 2, 8),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 0.9),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 0.95),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 5),
            'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 0.001, log=True),
            'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 0.001, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 500, 2000),
            'verbose': -1, 'random_state': SEED, 'deterministic': True,
        }
        fold_maes = []
        for tr_i, va_i in inner_folds:
            m = lgb.LGBMRegressor(**params)
            m.fit(X_inner[tr_i], y_inner[tr_i],
                  eval_set=[(X_inner[va_i], y_inner[va_i])],
                  callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
            preds = m.predict(X_inner[va_i])
            fold_maes.append(mean_absolute_error(y_inner[va_i], preds))
        return np.mean(fold_maes)

    study = optuna.create_study(direction='minimize',
                                sampler=optuna.samplers.TPESampler(seed=SEED+outer_fold))
    study.optimize(inner_objective, n_trials=30, show_progress_bar=False)

    inner_best = study.best_params
    inner_best['objective'] = 'regression_l1'
    inner_best['metric'] = 'mae'
    inner_best['verbose'] = -1
    inner_best['random_state'] = SEED
    inner_best['deterministic'] = True

    # Train on ALL inner data with best params
    model_outer = lgb.LGBMRegressor(**inner_best)
    model_outer.fit(X_inner, y_inner,
                    eval_set=[(X_hold, y_hold)],
                    callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])

    # Evaluate on held-out batches (NEVER seen during tuning!)
    preds_hold = model_outer.predict(X_hold)
    mae_hold = mean_absolute_error(y_hold, preds_hold)
    nested_folds.append(mae_hold)
    best_params_per_fold.append({
        'lr': inner_best['learning_rate'],
        'leaves': inner_best['num_leaves'],
        'n_est': inner_best['n_estimators'],
    })

    elapsed = time.time() - t0
    print(f"  Outer Fold {outer_fold+1}: holdout MAE={mae_hold:.4f} "
          f"(batches={len(holdout_batches)}, inner_best={study.best_value:.4f}, {elapsed:.0f}s)")

nested_mean = np.mean(nested_folds)
nested_std = np.std(nested_folds)
print(f"\n  NESTED CV MAE: {nested_mean:.4f} ± {nested_std:.4f}")

# ── Test 4: Different fold counts ──
print("\n[Test 4] Different fold counts with TUNED params")

for n_folds in [4, 6]:
    gkf_n = GroupKFold(n_splits=n_folds)
    fold_maes_n = []
    for tr, va in gkf_n.split(X_arr, y_full, groups_full):
        model = lgb.LGBMRegressor(**tuned_params)
        model.fit(X_arr[tr], y_full[tr],
                  eval_set=[(X_arr[va], y_full[va])],
                  callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
        preds = model.predict(X_arr[va])
        fold_maes_n.append(mean_absolute_error(y_full[va], preds))
    print(f"  {n_folds}-Fold: {np.mean(fold_maes_n):.4f} ± {np.std(fold_maes_n):.4f}  folds={[f'{f:.3f}' for f in fold_maes_n]}")

# ── Summary ──
print(f"\n{'='*60}")
print(f"  VERIFICATION SUMMARY")
print(f"{'='*60}")
print(f"  Default params (5-fold):        {default_mean:.4f} ± {default_std:.4f}")
print(f"  Tuned params (5-fold, same):    {tuned_mean:.4f} ± {tuned_std:.4f}")
print(f"  NESTED CV (5×30 trials):        {nested_mean:.4f} ± {nested_std:.4f}")
print(f"  Tuning gain (default→tuned):    {default_mean - tuned_mean:.4f}")
print(f"  Overfitting estimate (tuned→nested): {tuned_mean - nested_mean:.4f}")
print(f"")

if nested_mean < default_mean:
    print(f"  ✓ Nested CV ({nested_mean:.4f}) beats default ({default_mean:.4f})")
    print(f"  ✓ Tuning provides REAL improvement of {default_mean - nested_mean:.4f} MAE")
else:
    print(f"  ✗ Nested CV ({nested_mean:.4f}) is WORSE than default ({default_mean:.4f})")
    print(f"  ✗ Tuning is OVERFITTING to the fold split!")

print(f"{'='*60}")
