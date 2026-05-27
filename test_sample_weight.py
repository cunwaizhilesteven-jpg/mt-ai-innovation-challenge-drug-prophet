"""
Test sample weighting to address the low-yield batch prediction failure.
The model systematically over-predicts low-yield batches.
Hypothesis: upweighting low-yield batches forces the model to learn their signal.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from config import DATA_DIR, SEED, N_FOLDS
from strategies.claude_v28_lean70 import extract_features

train_series = pd.read_csv(DATA_DIR / "train_series.csv")
train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")
batch_ctrl = train_series[['batch_id', 'control_type']].drop_duplicates()

feats = extract_features(train_series)
data = feats.merge(train_labels, on='sample_id', how='inner')
data = data.merge(batch_ctrl, on='batch_id', how='left')
y = data['target_stable_mean']

drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
X = data.drop(columns=[c for c in drop if c in data.columns])
groups = data['batch_id']

# Target encoding
ctrl_cols = [c for c in X.columns if c.startswith('ctrl_')]
for cc in ctrl_cols:
    if X[cc].nunique() <= 1: continue
    enc = np.zeros(len(X))
    gkf = GroupKFold(n_splits=N_FOLDS)
    for tr, va in gkf.split(X, y, groups):
        tr_means = y.iloc[tr].groupby(X.iloc[tr][cc]).mean()
        enc[va] = X.iloc[va][cc].map(tr_means).fillna(y.mean())
    X[f'{cc}_target_enc'] = enc

params = {
    'objective': 'regression_l1', 'metric': 'mae',
    'learning_rate': 0.03, 'num_leaves': 10, 'max_depth': 5,
    'min_data_in_leaf': 4, 'feature_fraction': 0.7,
    'bagging_fraction': 0.8, 'bagging_freq': 2,
    'lambda_l1': 0.05, 'lambda_l2': 0.2,
    'verbose': -1, 'n_estimators': 800, 'random_state': SEED,
}

gkf = GroupKFold(n_splits=N_FOLDS)
meta = data[['sample_id', 'batch_id']].copy()
meta['target'] = y.values

# Test multiple weighting strategies
weight_strategies = {
    'uniform': None,
    'inverse_target': lambda t: 26.0 / (t + 1e-6),
    'inverse_sqrt': lambda t: np.sqrt(26.0 / (t + 1e-6)),
    'binary_low': lambda t: np.where(t < 20, 2.0, 1.0),
    'binary_vlow': lambda t: np.where(t < 17, 3.0, 1.0),
}

print("=== Sample Weighting Experiments ===\n")
best_mae = 999
best_name = ''

for name, weight_fn in weight_strategies.items():
    fold_maes = []
    fold_errors_low = []  # MAE on low-yield only
    fold_errors_high = []  # MAE on high-yield only

    for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_va, y_va = X.iloc[va], y.iloc[va]

        if weight_fn is not None:
            sample_weight = weight_fn(y_tr.values)
        else:
            sample_weight = None

        model = lgb.LGBMRegressor(**params)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                  sample_weight=sample_weight,
                  callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
        preds = model.predict(X_va)

        mae = mean_absolute_error(y_va, preds)
        fold_maes.append(mae)

        # Per-group analysis
        low_mask = y_va.values < 20
        if low_mask.sum() > 0:
            fold_errors_low.append(mean_absolute_error(y_va[low_mask], preds[low_mask]))
        high_mask = y_va.values >= 20
        if high_mask.sum() > 0:
            fold_errors_high.append(mean_absolute_error(y_va[high_mask], preds[high_mask]))

    mean_mae = np.mean(fold_maes)
    mean_low = np.mean(fold_errors_low) if fold_errors_low else 0
    mean_high = np.mean(fold_errors_high) if fold_errors_high else 0

    marker = " *** BEST" if mean_mae < best_mae else ""
    if mean_mae < best_mae:
        best_mae = mean_mae
        best_name = name

    print(f"  {name:20s}: CV={mean_mae:.4f} ±{np.std(fold_maes):.4f}  "
          f"Low={mean_low:.2f}  High={mean_high:.2f}{marker}")

print(f"\nBest: {best_name} (CV MAE = {best_mae:.4f})")
print(f"v28 baseline: 3.8149")
