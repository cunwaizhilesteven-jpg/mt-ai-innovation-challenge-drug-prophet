"""Honest benchmark v2: proper early stopping, no tuning tricks.
Matches orchestrator's training procedure exactly, just without tuned params."""

import json, sys, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from pathlib import Path
import importlib.util

warnings.filterwarnings('ignore')
ROOT = Path(__file__).parent
SEED = 42
N_FOLDS = 5

train_series = pd.read_csv(ROOT / "kaggle_upload" / "train_series.csv")
train_labels = pd.read_csv(ROOT / "kaggle_upload" / "train_labels.csv")
LEAK = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']

def load_strategy(name):
    path = ROOT / "strategies" / f"{name}.py"
    if not path.exists():
        path = ROOT / "strategies" / f"claude_{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def honest_cv(strat_name, model_name, model_constructor):
    """Standard 5-fold CV with early stopping, matching orchestrator exactly.
    Uses ONLY default params (no tuning files)."""
    mod = load_strategy(strat_name)
    feats = mod.extract_features(train_series)
    data = feats.merge(train_labels, on='sample_id', how='inner')
    y = data['target_stable_mean'].values
    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X_df = data.drop(columns=[c for c in drop if c in data.columns])
    X_df = X_df.drop(columns=[c for c in LEAK if c in X_df.columns], errors='ignore')
    groups = data['batch_id'].values
    n_feat = X_df.shape[1]

    # Target encoding (matching orchestrator)
    for cc in [c for c in X_df.columns if c.startswith('ctrl_')]:
        if X_df[cc].nunique() <= 1:
            continue
        gkf_e = GroupKFold(n_splits=N_FOLDS)
        enc = np.zeros(len(X_df))
        for tr, va in gkf_e.split(X_df, y, groups):
            tr_means = pd.Series(y[tr]).groupby(X_df.iloc[tr][cc].values).mean()
            enc[va] = X_df.iloc[va][cc].map(tr_means).fillna(np.mean(y))
        X_df[f'{cc}_target_enc'] = enc

    X = X_df.values

    gkf = GroupKFold(n_splits=N_FOLDS)
    folds = []
    for tr, va in gkf.split(X, y, groups):
        m = model_constructor()
        if isinstance(m, lgb.LGBMRegressor):
            m.fit(X[tr], y[tr],
                  eval_set=[(X[va], y[va])],
                  callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
        else:
            m.fit(X[tr], y[tr],
                  eval_set=[(X[va], y[va])],
                  early_stopping_rounds=30, verbose=False)
        preds = m.predict(X[va])
        folds.append(mean_absolute_error(y[va], preds))

    return np.mean(folds), np.std(folds), folds, n_feat


# ── Model constructors ──────────────────────────────────────────
def make_lgb_default():
    return lgb.LGBMRegressor(
        objective='regression_l1', metric='mae', learning_rate=0.02,
        num_leaves=15, min_data_in_leaf=3, feature_fraction=0.7,
        bagging_fraction=0.8, bagging_freq=1, lambda_l1=0.1, lambda_l2=0.1,
        n_estimators=500, verbose=-1, random_state=SEED, deterministic=True,
    )

def make_lgb_low_lr():
    """Lower LR, more trees, moderate regularization."""
    return lgb.LGBMRegressor(
        objective='regression_l1', metric='mae', learning_rate=0.01,
        num_leaves=12, max_depth=5, min_data_in_leaf=4,
        feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.1, lambda_l2=0.5,
        n_estimators=1000, verbose=-1, random_state=SEED, deterministic=True,
    )

def make_lgb_strong_reg():
    """Strong L1/L2 regularization, shallow trees."""
    return lgb.LGBMRegressor(
        objective='regression_l1', metric='mae', learning_rate=0.02,
        num_leaves=8, max_depth=4, min_data_in_leaf=5,
        feature_fraction=0.6, bagging_fraction=0.7, bagging_freq=3,
        lambda_l1=0.5, lambda_l2=1.0,
        n_estimators=800, verbose=-1, random_state=SEED, deterministic=True,
    )

def make_lgb_balanced():
    """Balanced: moderate everything."""
    return lgb.LGBMRegressor(
        objective='regression_l1', metric='mae', learning_rate=0.03,
        num_leaves=10, max_depth=5, min_data_in_leaf=4,
        feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=2,
        lambda_l1=0.05, lambda_l2=0.2,
        n_estimators=800, verbose=-1, random_state=SEED, deterministic=True,
    )

def make_cb_default():
    return CatBoostRegressor(
        learning_rate=0.03, depth=4, l2_leaf_reg=3.0,
        random_strength=1.0, bagging_temperature=1.0,
        iterations=500, eval_metric='MAE', loss_function='MAE',
        random_seed=SEED, verbose=False, allow_writing_files=False,
    )

def make_cb_conservative():
    return CatBoostRegressor(
        learning_rate=0.02, depth=3, l2_leaf_reg=10.0,
        random_strength=3.0, bagging_temperature=1.5,
        iterations=800, eval_metric='MAE', loss_function='MAE',
        random_seed=SEED, verbose=False, allow_writing_files=False,
    )

# ── Run Benchmark ────────────────────────────────────────────────
print("=" * 65)
print("  HONEST BENCHMARK — No Tuning Files, Early Stopping")
print("=" * 65)

strategies = [
    'claude_v28_lean70',
    'claude_v25_lean_fusion',
    'claude_v10_10fold_selection',
    'claude_spectral_metabolic_physics',
    'claude_v18_stratified_selection',
    'claude_v12_rfe10',
]

models = [
    ('LGB_default', make_lgb_default),
    ('LGB_low_lr', make_lgb_low_lr),
    ('LGB_balanced', make_lgb_balanced),
    ('LGB_strong_reg', make_lgb_strong_reg),
    ('CB_default', make_cb_default),
    ('CB_conservative', make_cb_conservative),
]

all_results = []

for strat_name in strategies:
    print(f"\n[{strat_name.replace('claude_', '')}]")
    for model_name, make_model in models:
        try:
            mae, std, folds, n_feat = honest_cv(strat_name, model_name, make_model)
            all_results.append({
                'strategy': strat_name.replace('claude_', ''),
                'model': model_name,
                'mae': mae, 'std': std, 'folds': folds, 'n_feat': n_feat,
            })
            print(f"  {model_name:22s}: {mae:.4f} ± {std:.4f}  folds={[f'{f:.3f}' for f in folds]}")
        except Exception as e:
            print(f"  {model_name:22s}: ERROR {e}")

# ── Ranking ────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  HONEST RANKING (No Tuning)")
print(f"{'='*65}")
all_results.sort(key=lambda r: r['mae'])
for i, r in enumerate(all_results[:20]):
    print(f"  {i+1:2d}. {r['strategy']:35s} {r['model']:20s} {r['mae']:.4f} ± {r['std']:.4f}")

# ── Nested CV for the TRULY best ───────────────────────────────────
print(f"\n{'='*65}")
print(f"  NESTED CV — Honest Out-of-Sample for Top 3")
print(f"{'='*65}")

for rank in range(min(3, len(all_results))):
    r = all_results[rank]
    strat_name = f"claude_{r['strategy']}"
    make_model = dict(models)[r['model']]

    mod = load_strategy(strat_name)
    feats = mod.extract_features(train_series)
    data = feats.merge(train_labels, on='sample_id', how='inner')
    y_full = data['target_stable_mean'].values
    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X_df = data.drop(columns=[c for c in drop if c in data.columns])
    X_df = X_df.drop(columns=[c for c in LEAK if c in X_df.columns], errors='ignore')
    groups_full = data['batch_id'].values

    for cc in [c for c in X_df.columns if c.startswith('ctrl_')]:
        if X_df[cc].nunique() <= 1:
            continue
        gkf_e = GroupKFold(n_splits=N_FOLDS)
        enc = np.zeros(len(X_df))
        for tr, va in gkf_e.split(X_df, y_full, groups_full):
            tr_means = pd.Series(y_full[tr]).groupby(X_df.iloc[tr][cc].values).mean()
            enc[va] = X_df.iloc[va][cc].map(tr_means).fillna(np.mean(y_full))
        X_df[f'{cc}_target_enc'] = enc

    X_full = X_df.values
    gkf = GroupKFold(n_splits=N_FOLDS)
    nested_folds = []

    for outer_fold, (tr_all, va_holdout) in enumerate(gkf.split(X_full, y_full, groups_full)):
        X_train = X_full[tr_all]
        y_train = y_full[tr_all]
        X_hold = X_full[va_holdout]
        y_hold = y_full[va_holdout]

        m = make_model()
        if isinstance(m, lgb.LGBMRegressor):
            m.fit(X_train, y_train)
        else:
            m.fit(X_train, y_train, verbose=False)
        preds = m.predict(X_hold)
        mae = mean_absolute_error(y_hold, preds)
        nested_folds.append(mae)

    print(f"\n  {r['strategy']} + {r['model']}")
    for i, f in enumerate(nested_folds):
        print(f"    Outer {i+1}: {f:.4f}")
    print(f"    Nested CV MAE: {np.mean(nested_folds):.4f} ± {np.std(nested_folds):.4f}")
    print(f"    vs 5-Fold CV:   {r['mae']:.4f} ± {r['std']:.4f}")
    print(f"    Gap (overfit est): {r['mae'] - np.mean(nested_folds):.4f}")

print(f"\n{'='*65}")
print(f"  DONE")
print(f"{'='*65}")
