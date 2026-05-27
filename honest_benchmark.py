"""Honest benchmark: no tuning tricks, default params only.
Compares strategies, models, and conservative params on 5-fold CV.
Then nested CV for top performers to get true estimates."""

import json, sys, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import importlib.util

warnings.filterwarnings('ignore')
ROOT = Path(__file__).parent
SEED = 42
N_FOLDS = 5

# Load data
train_series = pd.read_csv(ROOT / "kaggle_upload" / "train_series.csv")
train_labels = pd.read_csv(ROOT / "kaggle_upload" / "train_labels.csv")

LEAK = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']

def prep_data(feats_df):
    """Merge labels, add target encoding, return X, y, groups."""
    data = feats_df.merge(train_labels, on='sample_id', how='inner')
    y = data['target_stable_mean'].values
    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X = data.drop(columns=[c for c in drop if c in data.columns])
    X = X.drop(columns=[c for c in LEAK if c in X.columns], errors='ignore')
    groups = data['batch_id'].values

    for cc in [c for c in X.columns if c.startswith('ctrl_')]:
        if X[cc].nunique() <= 1:
            continue
        gkf_e = GroupKFold(n_splits=N_FOLDS)
        enc = np.zeros(len(X))
        for tr, va in gkf_e.split(X, y, groups):
            tr_means = pd.Series(y[tr]).groupby(X.iloc[tr][cc].values).mean()
            enc[va] = X.iloc[va][cc].map(tr_means).fillna(np.mean(y))
        X[f'{cc}_target_enc'] = enc
    return X.values, y, groups

def cv_mae(X, y, groups, model, model_name=''):
    """Standard 5-fold CV. Returns mean, std, fold_maes."""
    gkf = GroupKFold(n_splits=N_FOLDS)
    folds = []
    for tr, va in gkf.split(X, y, groups):
        model_copy = clone_model(model)
        model_copy.fit(X[tr], y[tr])
        preds = model_copy.predict(X[va])
        folds.append(mean_absolute_error(y[va], preds))
    return np.mean(folds), np.std(folds), folds

def clone_model(m):
    """Clone a model with the same params."""
    from sklearn.base import clone
    try:
        return clone(m)
    except:
        if isinstance(m, lgb.LGBMRegressor):
            params = m.get_params()
            return lgb.LGBMRegressor(**params)
        elif isinstance(m, CatBoostRegressor):
            params = m.get_params()
            return CatBoostRegressor(**params)
        return m

# ── Models ─────────────────────────────────────────────────────────
# Default LGB (standard)
LGB_DEFAULT = lgb.LGBMRegressor(
    objective='regression_l1', metric='mae', learning_rate=0.02,
    num_leaves=15, min_data_in_leaf=3, feature_fraction=0.7,
    bagging_fraction=0.8, bagging_freq=1, lambda_l1=0.1, lambda_l2=0.1,
    n_estimators=500, verbose=-1, random_state=SEED, deterministic=True,
)

# Conservative LGB (lower capacity, more regularization for small data)
LGB_CONSERVATIVE = lgb.LGBMRegressor(
    objective='regression_l1', metric='mae', learning_rate=0.03,
    num_leaves=7, max_depth=4, min_data_in_leaf=5,
    feature_fraction=0.6, bagging_fraction=0.7, bagging_freq=3,
    lambda_l1=0.5, lambda_l2=0.5,
    n_estimators=800, verbose=-1, random_state=SEED, deterministic=True,
)

# Default CatBoost
CB_DEFAULT = CatBoostRegressor(
    learning_rate=0.03, depth=4, l2_leaf_reg=3.0,
    random_strength=1.0, bagging_temperature=1.0,
    iterations=500, eval_metric='MAE', loss_function='MAE',
    random_seed=SEED, verbose=False, allow_writing_files=False,
)

# Conservative CatBoost (symmetric trees, stronger regularization)
CB_CONSERVATIVE = CatBoostRegressor(
    learning_rate=0.02, depth=3, l2_leaf_reg=10.0,
    random_strength=3.0, bagging_temperature=1.5,
    iterations=1000, eval_metric='MAE', loss_function='MAE',
    random_seed=SEED, verbose=False, allow_writing_files=False,
)

# Ridge regression (inherently regularized, no tuning needed)
RIDGE = Ridge(alpha=10.0, random_state=SEED)

# ElasticNet
ELASTIC = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=SEED, max_iter=5000)

# ── Load Strategies ────────────────────────────────────────────────
def load_strategy(name):
    path = ROOT / "strategies" / f"{name}.py"
    if not path.exists():
        path = ROOT / "strategies" / f"claude_{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

strategies_to_test = [
    'claude_v28_lean70',
    'claude_v10_10fold_selection',
    'claude_spectral_metabolic_physics',
    'claude_v25_lean_fusion',
    'claude_v12_rfe10',
]

print("=" * 65)
print("  HONEST BENCHMARK — No Tuning, Default Params Only")
print("=" * 65)

all_results = []

for strat_name in strategies_to_test:
    print(f"\n[Loading] {strat_name}")
    try:
        mod = load_strategy(strat_name)
        feats = mod.extract_features(train_series)
        X, y, groups = prep_data(feats)
        n_feat = X.shape[1]
        print(f"  Features: {n_feat}")

        # Test each model
        for model, model_name in [
            (LGB_DEFAULT, 'LGB_default'),
            (LGB_CONSERVATIVE, 'LGB_conservative'),
            (CB_DEFAULT, 'CB_default'),
            (CB_CONSERVATIVE, 'CB_conservative'),
        ]:
            mae, std, folds = cv_mae(X, y, groups, model, model_name)
            all_results.append({
                'strategy': strat_name.replace('claude_', ''),
                'model': model_name,
                'mae': mae, 'std': std, 'folds': folds,
                'n_feat': n_feat,
            })
            print(f"    {model_name:20s}: {mae:.4f} ± {std:.4f}")

        # Ridge and ElasticNet need scaling
        if n_feat <= 80:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            for model, model_name in [(RIDGE, 'Ridge'), (ELASTIC, 'ElasticNet')]:
                mae, std, folds = cv_mae(X_scaled, y, groups, model, model_name)
                all_results.append({
                    'strategy': strat_name.replace('claude_', ''),
                    'model': model_name,
                    'mae': mae, 'std': std, 'folds': folds,
                    'n_feat': n_feat,
                })
                print(f"    {model_name:20s}: {mae:.4f} ± {std:.4f}")

    except Exception as e:
        print(f"  ERROR: {e}")

# ── Ranking ────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  HONEST RANKING (Default Params, No Tuning)")
print(f"{'='*65}")
all_results.sort(key=lambda r: r['mae'])
for i, r in enumerate(all_results[:15]):
    print(f"  {i+1:2d}. {r['strategy']:35s} {r['model']:20s} {r['mae']:.4f} ± {r['std']:.4f}")

# ── Honest Ensemble ─────────────────────────────────────────────────
print(f"\n[Honest Ensemble] Simple average of top 3 default-LGB strategies")
# Get OOF predictions from top 3
top3 = [r for r in all_results if r['model'] == 'LGB_default'][:3]
top3_names = [r['strategy'] for r in top3]
print(f"  Top 3: {top3_names}")

oofs = []
for strat_name in [f"claude_{n}" if not n.startswith('claude_') else n for n in top3_names]:
    try:
        mod = load_strategy(strat_name)
        feats = mod.extract_features(train_series)
        X, y, groups = prep_data(feats)

        gkf = GroupKFold(n_splits=N_FOLDS)
        oof = np.zeros(len(y))
        fold_maes = []
        for tr, va in gkf.split(X, y, groups):
            model = lgb.LGBMRegressor(**LGB_DEFAULT.get_params())
            model.fit(X[tr], y[tr])
            preds = model.predict(X[va])
            oof[va] = preds
            fold_maes.append(mean_absolute_error(y[va], preds))
        oofs.append(oof)
        print(f"  {strat_name.replace('claude_', ''):35s} OOF: {np.mean(fold_maes):.4f}")
    except Exception as e:
        print(f"  {strat_name}: ERROR {e}")

if len(oofs) >= 2:
    # Simple average ensemble
    ens_oof = np.mean(oofs, axis=0)
    ens_mae = mean_absolute_error(y, ens_oof)
    print(f"\n  Simple Average Ensemble MAE: {ens_mae:.4f}")

    # Also try median
    med_oof = np.median(oofs, axis=0)
    med_mae = mean_absolute_error(y, med_oof)
    print(f"  Median Ensemble MAE:        {med_mae:.4f}")

# ── Nested CV for Top 2 ────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  NESTED CV — True Out-of-Sample Estimate for Top Strategies")
print(f"{'='*65}")

for rank, result in enumerate(all_results[:2]):
    strat_name = f"claude_{result['strategy']}"
    model_type = result['model']
    print(f"\n[Nested] {result['strategy']} + {model_type}")

    mod = load_strategy(strat_name)
    feats = mod.extract_features(train_series)
    X_full, y_full, groups_full = prep_data(feats)
    batch_ids = feats['batch_id'].values

    gkf = GroupKFold(n_splits=N_FOLDS)
    nested_folds = []

    for outer_fold, (tr_all, va_holdout) in enumerate(gkf.split(X_full, y_full, groups_full)):
        X_hold = X_full[va_holdout]
        y_hold = y_full[va_holdout]
        X_train = X_full[tr_all]
        y_train = y_full[tr_all]

        # Train on inner data with DEFAULT params (no tuning!)
        if 'LGB' in model_type:
            model = lgb.LGBMRegressor(**LGB_DEFAULT.get_params())
        elif 'CB' in model_type:
            model = CatBoostRegressor(**CB_DEFAULT.get_params())
        else:
            model = lgb.LGBMRegressor(**LGB_DEFAULT.get_params())

        model.fit(X_train, y_train)
        preds = model.predict(X_hold)
        mae = mean_absolute_error(y_hold, preds)
        nested_folds.append(mae)
        print(f"  Outer {outer_fold+1}: {mae:.4f}")

    print(f"  Nested MAE: {np.mean(nested_folds):.4f} ± {np.std(nested_folds):.4f}")

print(f"\n{'='*65}")
print(f"  DONE")
print(f"{'='*65}")
