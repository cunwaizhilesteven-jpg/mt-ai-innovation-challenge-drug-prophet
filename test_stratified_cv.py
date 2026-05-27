"""
Test stratified CV: ensure each fold has balanced target distribution.
Current GroupKFold creates folds where low-yield batches cluster together,
leading to unstable training. Stratified folds should improve both CV reliability
and model training.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
from config import DATA_DIR, SEED, N_FOLDS
from strategies.claude_v28_lean70 import extract_features

train_series = pd.read_csv(DATA_DIR / "train_series.csv")
train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")
batch_ctrl = train_series[['batch_id', 'control_type', 'window_pct']].drop_duplicates()

feats = extract_features(train_series)
data = feats.merge(train_labels, on='sample_id', how='inner')
data = data.merge(batch_ctrl, on='batch_id', how='left')
y = data['target_stable_mean']

drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type', 'window_pct']
X = data.drop(columns=[c for c in drop if c in data.columns])
groups = data['batch_id']
meta = data[['sample_id', 'batch_id']].copy()
meta['target'] = y.values

# Target encoding on full data (not CV — for simplicity)
ctrl_cols = [c for c in X.columns if c.startswith('ctrl_')]
for cc in ctrl_cols:
    if X[cc].nunique() <= 1: continue
    X[f'{cc}_target_enc'] = X[cc].map(y.groupby(X[cc]).mean()).fillna(y.mean())

# Get per-batch target for stratification
batch_targets = y.groupby(groups).mean()
batch_ids = batch_targets.index.values
batch_target_vals = batch_targets.values

# Create stratified folds
rng = np.random.RandomState(SEED)
# Sort batches by target to create strata
sorted_idx = np.argsort(batch_target_vals)
sorted_batches = batch_ids[sorted_idx]
sorted_targets = batch_target_vals[sorted_idx]

# Assign to folds in round-robin fashion (ensures each fold has similar target distribution)
fold_assignments = {}
for i, bid in enumerate(sorted_batches):
    fold_assignments[bid] = i % N_FOLDS

# Map sample-level fold assignments
meta['fold'] = meta['batch_id'].map(fold_assignments)

params = {
    'objective': 'regression_l1', 'metric': 'mae',
    'learning_rate': 0.03, 'num_leaves': 10, 'max_depth': 5,
    'min_data_in_leaf': 4, 'feature_fraction': 0.7,
    'bagging_fraction': 0.8, 'bagging_freq': 2,
    'lambda_l1': 0.05, 'lambda_l2': 0.2,
    'verbose': -1, 'n_estimators': 800, 'random_state': SEED,
}

# Also use orchestrator's aggressive params for comparison
params_agg = {
    'objective': 'regression_l1', 'metric': 'mae',
    'learning_rate': 0.1306, 'num_leaves': 62, 'max_depth': 9,
    'min_data_in_leaf': 3, 'feature_fraction': 0.742,
    'bagging_fraction': 0.620, 'bagging_freq': 2,
    'lambda_l1': 9.15e-05, 'lambda_l2': 1.88e-08,
    'verbose': -1, 'n_estimators': 1392, 'random_state': SEED,
}

for label, p in [("Balanced", params), ("Aggressive (v28 tuned)", params_agg)]:
    print(f"\n=== {label} Params ===")
    fold_maes = []
    fold_low_maes = []
    fold_high_maes = []
    fold_batches = []

    for fold in range(N_FOLDS):
        va_mask = meta['fold'] == fold
        tr_mask = ~va_mask

        X_tr = X[tr_mask].reset_index(drop=True)
        y_tr = y[tr_mask].reset_index(drop=True)
        X_va = X[va_mask].reset_index(drop=True)
        y_va = y[va_mask].reset_index(drop=True)

        va_batches = meta[va_mask]['batch_id'].unique()
        fold_batches.append(list(va_batches))

        model = lgb.LGBMRegressor(**p)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                  callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
        preds = model.predict(X_va)
        mae = mean_absolute_error(y_va, preds)
        fold_maes.append(mae)

        low_m = y_va < 20
        if low_m.sum() > 0:
            fold_low_maes.append(mean_absolute_error(y_va[low_m], preds[low_m]))
        high_m = y_va >= 20
        if high_m.sum() > 0:
            fold_high_maes.append(mean_absolute_error(y_va[high_m], preds[high_m]))

        va_targets = y_va.values
        print(f"  Fold {fold+1}: MAE={mae:.4f}  batches={len(va_batches)}  "
              f"target_range=[{va_targets.min():.1f}-{va_targets.max():.1f}]  "
              f"n_low={low_m.sum()}  n_high={high_m.sum()}")

    print(f"  Mean MAE: {np.mean(fold_maes):.4f} ± {np.std(fold_maes):.4f}")
    print(f"  Low-yield MAE: {np.mean(fold_low_maes):.2f}" if fold_low_maes else "")
    print(f"  High-yield MAE: {np.mean(fold_high_maes):.2f}" if fold_high_maes else "")

# Compare with standard GroupKFold
print("\n=== Standard GroupKFold (for comparison) ===")
from sklearn.model_selection import GroupKFold
gkf = GroupKFold(n_splits=N_FOLDS)
for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
    y_va = y.iloc[va]
    va_batches = groups.iloc[va].unique()
    print(f"  Fold {fold+1}: batches={len(va_batches)}  "
          f"target_range=[{y_va.min():.1f}-{y_va.max():.1f}]")
