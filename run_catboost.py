"""
Plan 1: CatBoost on v28's 67 golden features.
Tests whether CatBoost's symmetric trees + native anti-overfitting
beats LightGBM on 45-batch fermentation data.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from config import DATA_DIR, RUNS_DIR, SEED, N_FOLDS

from strategies.claude_v28_lean70 import extract_features


def add_target_encoding_cv(X, y, groups, cat_col):
    """Out-of-fold target encoding to prevent leakage."""
    enc = np.zeros(len(X))
    gkf = GroupKFold(n_splits=N_FOLDS)
    for tr, va in gkf.split(X, y, groups):
        tr_means = y.iloc[tr].groupby(X.iloc[tr][cat_col]).mean()
        enc[va] = X.iloc[va][cat_col].map(tr_means).fillna(y.mean())
    return enc


def main():
    print("=" * 60)
    print("  Plan 1: CatBoost on v28's 67 Golden Features")
    print("=" * 60)

    train_series = pd.read_csv(DATA_DIR / "train_series.csv")
    train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")
    test_series = pd.read_csv(DATA_DIR / "test_series.csv")

    # ── Feature extraction ──
    feats = extract_features(train_series)
    data = feats.merge(train_labels, on='sample_id', how='inner')
    y = data['target_stable_mean']

    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X = data.drop(columns=[c for c in drop if c in data.columns])
    groups = data['batch_id']

    # ── Target encoding ──
    ctrl_cols = [c for c in X.columns if c.startswith('ctrl_')]
    for cc in ctrl_cols:
        if X[cc].nunique() <= 1:
            continue
        X[f'{cc}_target_enc'] = add_target_encoding_cv(X, y, groups, cc)
    print(f"  Features: {X.shape[1]} (with target encoding)")

    # ── CatBoost params: conservative for 45 batches ──
    cb_params = {
        'loss_function': 'MAE',
        'learning_rate': 0.03,
        'depth': 5,
        'l2_leaf_reg': 7,
        'random_seed': SEED,
        'verbose': False,
        'allow_writing_files': False,
        'iterations': 800,
        'early_stopping_rounds': 50,
    }

    # ── 5-Fold CV ──
    gkf = GroupKFold(n_splits=N_FOLDS)
    oof = np.zeros(len(y))
    fold_maes = []

    print(f"\n  CatBoost 5-Fold CV:")
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_va, y_va = X.iloc[va], y.iloc[va]

        model = CatBoostRegressor(**cb_params)
        model.fit(X_tr, y_tr, eval_set=(X_va, y_va), silent=True)

        preds = model.predict(X_va)
        oof[va] = preds
        mae = mean_absolute_error(y_va, preds)
        fold_maes.append(mae)
        print(f"    Fold {fold+1}: MAE = {mae:.5f}")

    cv_mean, cv_std = np.mean(fold_maes), np.std(fold_maes)
    print(f"\n  CatBoost CV MAE: {cv_mean:.5f} ± {cv_std:.5f}")

    # ── Full model + test prediction ──
    model_full = CatBoostRegressor(**cb_params)
    model_full.fit(X, y, silent=True)

    # Test features
    test_feats = extract_features(test_series)
    X_test = test_feats.drop(columns=[c for c in drop if c in test_feats.columns])

    # Target encoding for test (full-data encoding, not CV)
    for cc in ctrl_cols:
        if X[cc].nunique() <= 1:
            continue
        enc_col = f'{cc}_target_enc'
        train_means = y.groupby(X[cc]).mean()
        if cc in X_test.columns:
            X_test[enc_col] = X_test[cc].map(train_means).fillna(y.mean())

    # Align columns
    for c in X.columns:
        if c not in X_test.columns:
            X_test[c] = 0
    X_test = X_test[X.columns]

    test_preds = model_full.predict(X_test)

    # ── Save outputs ──
    oof_dir = RUNS_DIR / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = RUNS_DIR / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    # OOF predictions (for ensemble)
    oof_df = data[['sample_id', 'batch_id']].copy()
    oof_df['catboost_pred'] = oof
    oof_df['target'] = y.values
    oof_df.to_csv(oof_dir / "catboost_v28.csv", index=False)

    # Test predictions
    sub = test_feats[['sample_id']].copy()
    sub['target_stable_mean'] = test_preds
    sub.to_csv(pred_dir / "catboost_v28.csv", index=False)

    # Metrics
    metrics = {
        'model': 'CatBoost',
        'features': 'v28_lean70',
        'cv_mae': float(cv_mean),
        'cv_std': float(cv_std),
        'fold_maes': [float(m) for m in fold_maes],
        'n_features': X.shape[1],
    }
    json.dump(metrics, open(RUNS_DIR / "catboost_v28_metrics.json", 'w'), indent=2)

    print(f"\n  Saved: runs/oof/catboost_v28.csv")
    print(f"  Saved: runs/predictions/catboost_v28.csv")
    print(f"  Saved: runs/catboost_v28_metrics.json")
    print(f"\n  === CatBoost CV MAE: {cv_mean:.5f} ± {cv_std:.5f} ===")


if __name__ == '__main__':
    main()
