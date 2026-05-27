"""
Plan 2: SciPy-optimized weighted ensemble of LGBM + CatBoost (and optionally v25).
Uses OOF predictions to find optimal weights that minimize MAE,
then generates a weighted ensemble submission.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from config import DATA_DIR, RUNS_DIR, SEED, N_FOLDS, LGB_PARAMS

from strategies.claude_v28_lean70 import extract_features as extract_v28
# Try loading v25 for 3-model ensemble
try:
    from strategies.claude_v25_lean_fusion import extract_features as extract_v25
    HAS_V25 = True
except Exception:
    HAS_V25 = False
    print("  Note: v25 not available, using 2-model ensemble only")


def add_target_encoding_cv(X, y, groups, cat_col):
    enc = np.zeros(len(X))
    gkf = GroupKFold(n_splits=N_FOLDS)
    for tr, va in gkf.split(X, y, groups):
        tr_means = y.iloc[tr].groupby(X.iloc[tr][cat_col]).mean()
        enc[va] = X.iloc[va][cat_col].map(tr_means).fillna(y.mean())
    return enc


def prepare_X_y(extract_fn, train_series, train_labels):
    """Extract features and prepare X, y, groups with target encoding."""
    feats = extract_fn(train_series)
    data = feats.merge(train_labels, on='sample_id', how='inner')
    y = data['target_stable_mean']

    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X = data.drop(columns=[c for c in drop if c in data.columns])
    groups = data['batch_id']

    ctrl_cols = [c for c in X.columns if c.startswith('ctrl_')]
    for cc in ctrl_cols:
        if X[cc].nunique() <= 1:
            continue
        X[f'{cc}_target_enc'] = add_target_encoding_cv(X, y, groups, cc)

    return X, y, groups, data[['sample_id', 'batch_id']]


def generate_oof_lgb(X, y, groups, params=None):
    """Generate LGBM out-of-fold predictions."""
    if params is None:
        params = {
            'objective': 'regression_l1',
            'metric': 'mae',
            'learning_rate': 0.03,
            'num_leaves': 10,
            'max_depth': 5,
            'min_data_in_leaf': 4,
            'feature_fraction': 0.7,
            'bagging_fraction': 0.8,
            'bagging_freq': 2,
            'lambda_l1': 0.05,
            'lambda_l2': 0.2,
            'verbose': -1,
            'n_estimators': 800,
            'random_state': SEED,
        }

    gkf = GroupKFold(n_splits=N_FOLDS)
    oof = np.zeros(len(y))
    fold_maes = []

    for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_va, y_va = X.iloc[va], y.iloc[va]

        model = lgb.LGBMRegressor(**params)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                  callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
        preds = model.predict(X_va)
        oof[va] = preds
        mae = mean_absolute_error(y_va, preds)
        fold_maes.append(mae)

    return oof, fold_maes


def generate_test_preds(extract_fn, X_train, y_train, test_series, params=None):
    """Train on full training set, predict test."""
    if params is None:
        params = {
            'objective': 'regression_l1',
            'metric': 'mae',
            'learning_rate': 0.03,
            'num_leaves': 10,
            'max_depth': 5,
            'min_data_in_leaf': 4,
            'feature_fraction': 0.7,
            'bagging_fraction': 0.8,
            'bagging_freq': 2,
            'lambda_l1': 0.05,
            'lambda_l2': 0.2,
            'verbose': -1,
            'n_estimators': 800,
            'random_state': SEED,
        }

    test_feats = extract_fn(test_series)
    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X_test = test_feats.drop(columns=[c for c in drop if c in test_feats.columns])

    ctrl_cols = [c for c in X_train.columns if c.startswith('ctrl_')]
    for cc in ctrl_cols:
        enc_col = f'{cc}_target_enc'
        if enc_col in X_train.columns:
            train_means = y_train.groupby(X_train[cc]).mean()
            if cc in X_test.columns:
                X_test[enc_col] = X_test[cc].map(train_means).fillna(y_train.mean())

    for c in X_train.columns:
        if c not in X_test.columns:
            X_test[c] = 0
    X_test = X_test[X_train.columns]

    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train)
    return model.predict(X_test), test_feats[['sample_id']]


def optimize_weights(oof_list, y_true):
    """Use SciPy to find optimal ensemble weights minimizing MAE."""
    oofs = np.column_stack(oof_list)
    n_models = oofs.shape[1]

    def objective(w):
        pred = oofs @ w
        return mean_absolute_error(y_true, pred)

    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bounds = [(0, 1) for _ in range(n_models)]
    x0 = np.ones(n_models) / n_models

    result = minimize(objective, x0, method='SLSQP',
                      bounds=bounds, constraints=constraints,
                      options={'ftol': 1e-12, 'maxiter': 10000})

    return result.x, result.fun


def main():
    print("=" * 60)
    print("  Plan 2: SciPy-Optimized Ensemble Fusion")
    print("=" * 60)

    train_series = pd.read_csv(DATA_DIR / "train_series.csv")
    train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")
    test_series = pd.read_csv(DATA_DIR / "test_series.csv")

    # ── Step 1: Generate LGBM OOF (v28 features) ──
    print("\n[1/4] Generating LGBM OOF (v28 features)...")
    X_v28, y_v28, groups_v28, meta_v28 = prepare_X_y(extract_v28, train_series, train_labels)
    lgb_oof, lgb_folds = generate_oof_lgb(X_v28, y_v28, groups_v28)
    lgb_mae = np.mean(lgb_folds)
    print(f"  LGBM v28 CV MAE: {lgb_mae:.5f} ± {np.std(lgb_folds):.5f}")

    # ── Step 2: Load CatBoost OOF ──
    print("\n[2/4] Loading CatBoost OOF...")
    cb_oof_path = RUNS_DIR / "oof" / "catboost_v28.csv"
    if cb_oof_path.exists():
        cb_oof_df = pd.read_csv(cb_oof_path)
        catboost_oof = cb_oof_df['catboost_pred'].values
        # Verify alignment
        assert len(catboost_oof) == len(y_v28), "OOF length mismatch!"
        cb_mae = mean_absolute_error(y_v28, catboost_oof)
        print(f"  CatBoost v28 OOF MAE: {cb_mae:.5f}")
        has_cb = True
    else:
        print(f"  CatBoost OOF not found at {cb_oof_path}, skipping...")
        print(f"  Run 'python run_catboost.py' first!")
        has_cb = False

    # ── Step 3: Generate v25 OOF (if available) ──
    has_v25 = False
    if HAS_V25:
        print("\n[3/4] Generating LGBM OOF (v25 features)...")
        X_v25, y_v25, groups_v25, meta_v25 = prepare_X_y(extract_v25, train_series, train_labels)
        # Ensure same sample ordering as v28
        v25_oof_raw, v25_folds = generate_oof_lgb(X_v25, y_v25, groups_v25)
        v25_mae = np.mean(v25_folds)
        print(f"  LGBM v25 CV MAE: {v25_mae:.5f} ± {np.std(v25_folds):.5f}")

        # Reorder v25 oof to match v28 order (by sample_id)
        v25_meta = meta_v25.copy()
        v25_meta['v25_oof'] = v25_oof_raw
        v28_meta = meta_v28.copy()
        merged = v28_meta.merge(v25_meta[['sample_id', 'v25_oof']], on='sample_id', how='left')
        v25_oof = merged['v25_oof'].fillna(y_v28.mean()).values
        has_v25 = True
    else:
        print("\n[3/4] v25 not available, skipping...")

    # ── Step 4: SciPy optimization ──
    print("\n[4/4] SciPy weight optimization...")
    oof_list = [lgb_oof]
    names = ['LGBM_v28']
    if has_cb:
        oof_list.append(catboost_oof)
        names.append('CatBoost_v28')
    if has_v25:
        oof_list.append(v25_oof)
        names.append('LGBM_v25')

    weights, opt_mae = optimize_weights(oof_list, y_v28)
    print(f"\n  Optimized weights (min OOF MAE = {opt_mae:.5f}):")
    for name, w in zip(names, weights):
        print(f"    {name}: {w:.4f} ({w*100:.1f}%)")

    # ── Ensemble test predictions ──
    print("\n  Generating ensemble test predictions...")

    # LGBM v28 test preds
    lgb_test, test_meta = generate_test_preds(extract_v28, X_v28, y_v28, test_series)
    test_preds_list = [lgb_test]

    if has_cb:
        cb_sub = pd.read_csv(RUNS_DIR / "predictions" / "catboost_v28.csv")
        test_preds_list.append(cb_sub['target_stable_mean'].values)

    if has_v25:
        # Ensure same column alignment
        # v25 features may have different columns than v28
        X_v25_aligned = X_v25.copy()
        v25_test_preds, _ = generate_test_preds(extract_v25, X_v25_aligned, y_v25, test_series)
        test_preds_list.append(v25_test_preds)

    # Weighted ensemble
    ensemble_preds = np.zeros(len(test_preds_list[0]))
    for w, preds in zip(weights, test_preds_list):
        ensemble_preds += w * preds

    sub = test_meta.copy()
    sub['target_stable_mean'] = ensemble_preds
    pred_dir = RUNS_DIR / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    sub.to_csv(pred_dir / "ensemble_scipy.csv", index=False)

    # ── Also generate LGBM v28 solo submission ──
    sub_lgb = test_meta.copy()
    sub_lgb['target_stable_mean'] = lgb_test
    sub_lgb.to_csv(pred_dir / "lgbm_v28.csv", index=False)

    # ── Save ensemble config ──
    ensemble_cfg = {
        'models': names,
        'weights': [float(w) for w in weights],
        'oof_mae_optimized': float(opt_mae),
        'individual_maes': {
            'LGBM_v28': float(lgb_mae),
        },
    }
    if has_cb:
        ensemble_cfg['individual_maes']['CatBoost_v28'] = float(cb_mae)
    if has_v25:
        ensemble_cfg['individual_maes']['LGBM_v25'] = float(v25_mae)

    json.dump(ensemble_cfg, open(RUNS_DIR / "ensemble_scipy_config.json", 'w'), indent=2)

    print(f"\n  Saved: runs/predictions/ensemble_scipy.csv")
    print(f"  Saved: runs/predictions/lgbm_v28.csv")
    print(f"  Saved: runs/ensemble_scipy_config.json")

    print(f"\n{'='*60}")
    print(f"  Ensemble OOF MAE: {opt_mae:.5f}")
    print(f"  Individual LGBM v28: {lgb_mae:.5f}")
    if has_cb:
        print(f"  Individual CatBoost v28: {cb_mae:.5f}")
    if has_v25:
        print(f"  Individual LGBM v25: {v25_mae:.5f}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
