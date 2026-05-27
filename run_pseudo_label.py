"""
Plan 3: Pseudo-Labeling — semi-supervised learning to expand the 45-batch training set.
Uses high-confidence ensemble predictions on test set as pseudo-labels,
then retrains with expanded data.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from config import DATA_DIR, RUNS_DIR, SEED, N_FOLDS

from strategies.claude_v28_lean70 import extract_features as extract_v28


def add_target_encoding_cv(X, y, groups, cat_col):
    enc = np.zeros(len(X))
    gkf = GroupKFold(n_splits=N_FOLDS)
    for tr, va in gkf.split(X, y, groups):
        tr_means = y.iloc[tr].groupby(X.iloc[tr][cat_col]).mean()
        enc[va] = X.iloc[va][cat_col].map(tr_means).fillna(y.mean())
    return enc


def prepare_features(extract_fn, series, labels=None):
    """Extract features and merge with labels if provided."""
    feats = extract_fn(series)
    if labels is not None:
        data = feats.merge(labels, on='sample_id', how='inner')
    else:
        data = feats

    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X = data.drop(columns=[c for c in drop if c in data.columns])
    meta = data[['sample_id', 'batch_id']].copy()

    return X, meta


def train_ensemble_and_predict(X_train, y_train, X_test, ctrl_cols):
    """Train both LGBM and CatBoost, predict test, return predictions + per-model preds."""

    # LGBM
    lgb_params = {
        'objective': 'regression_l1', 'metric': 'mae',
        'learning_rate': 0.03, 'num_leaves': 10, 'max_depth': 5,
        'min_data_in_leaf': 4, 'feature_fraction': 0.7,
        'bagging_fraction': 0.8, 'bagging_freq': 2,
        'lambda_l1': 0.05, 'lambda_l2': 0.2,
        'verbose': -1, 'n_estimators': 800, 'random_state': SEED,
    }
    lgb_model = lgb.LGBMRegressor(**lgb_params)
    lgb_model.fit(X_train, y_train)
    lgb_preds = lgb_model.predict(X_test)

    # CatBoost
    cb_params = {
        'loss_function': 'MAE', 'learning_rate': 0.03,
        'depth': 5, 'l2_leaf_reg': 7,
        'random_seed': SEED, 'verbose': False,
        'allow_writing_files': False, 'iterations': 800,
    }
    cb_model = CatBoostRegressor(**cb_params)
    cb_model.fit(X_train, y_train, silent=True)
    cb_preds = cb_model.predict(X_test)

    # Ensemble (simple average, will optimize weights later if needed)
    ensemble_preds = (lgb_preds + cb_preds) / 2.0

    return ensemble_preds, lgb_preds, cb_preds


def select_confident_samples(ensemble_preds, lgb_preds, cb_preds, test_meta,
                              target_range=(12, 33), max_disagreement=2.0,
                              max_samples=15):
    """Select high-confidence pseudo-labels.

    Criteria:
    1. Prediction within reasonable target range (not outlier yields)
    2. LGBM and CatBoost agree closely (low model disagreement)
    3. Take up to max_samples
    """
    disagreement = np.abs(lgb_preds - cb_preds)

    in_range = (ensemble_preds >= target_range[0]) & (ensemble_preds <= target_range[1])
    low_disagreement = disagreement < max_disagreement

    # Combined confidence score (lower = more confident)
    # Normalize both factors to [0, 1]
    range_score = np.minimum(
        np.abs(ensemble_preds - 26.0) / 10.0,  # distance from mean
        1.0
    )
    disagreement_score = disagreement / max_disagreement  # already in [0, 1] for selected
    confidence = 1.0 - (range_score + disagreement_score) / 2.0

    eligible = in_range & low_disagreement
    eligible_indices = np.where(eligible)[0]

    if len(eligible_indices) == 0:
        print("  WARNING: No samples pass confidence criteria, relaxing...")
        eligible = in_range  # At least require in-range
        eligible_indices = np.where(eligible)[0]

    if len(eligible_indices) > max_samples:
        # Pick top max_samples by confidence
        conf_scores = confidence[eligible_indices]
        top_k = np.argsort(conf_scores)[-max_samples:]
        selected = eligible_indices[top_k]
    else:
        selected = eligible_indices

    return selected, confidence[selected] if len(selected) > 0 else []


def run_cv_with_pseudo(X_original, y_original, groups_original,
                        X_pseudo, y_pseudo, groups_pseudo):
    """Run 5-fold CV with original + pseudo-labeled data."""
    X_all = pd.concat([X_original, X_pseudo], ignore_index=True)
    y_all = pd.concat([y_original, y_pseudo], ignore_index=True)
    groups_all = pd.concat([groups_original.astype(str), groups_pseudo.astype(str)], ignore_index=True)

    lgb_params = {
        'objective': 'regression_l1', 'metric': 'mae',
        'learning_rate': 0.03, 'num_leaves': 10, 'max_depth': 5,
        'min_data_in_leaf': 4, 'feature_fraction': 0.7,
        'bagging_fraction': 0.8, 'bagging_freq': 2,
        'lambda_l1': 0.05, 'lambda_l2': 0.2,
        'verbose': -1, 'n_estimators': 800, 'random_state': SEED,
    }

    gkf = GroupKFold(n_splits=N_FOLDS)
    oof = np.zeros(len(y_all))
    fold_maes = []

    for fold, (tr, va) in enumerate(gkf.split(X_all, y_all, groups_all)):
        X_tr, y_tr = X_all.iloc[tr], y_all.iloc[tr]
        X_va, y_va = X_all.iloc[va], y_all.iloc[va]

        model = lgb.LGBMRegressor(**lgb_params)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                  callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
        preds = model.predict(X_va)
        oof[va] = preds
        mae = mean_absolute_error(y_va, preds)
        fold_maes.append(mae)

    # Also compute MAE on original samples only
    orig_mask = np.zeros(len(y_all), dtype=bool)
    orig_mask[:len(y_original)] = True
    orig_oof = oof[orig_mask]
    orig_y = y_all[orig_mask].values
    orig_mae = mean_absolute_error(orig_y, orig_oof)

    return np.mean(fold_maes), np.std(fold_maes), fold_maes, orig_mae, oof


def main():
    print("=" * 60)
    print("  Plan 3: Pseudo-Labeling (Semi-Supervised Learning)")
    print("=" * 60)

    train_series = pd.read_csv(DATA_DIR / "train_series.csv")
    train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")
    test_series = pd.read_csv(DATA_DIR / "test_series.csv")

    # ── Step 1: Prepare original training features ──
    print("\n[1/5] Preparing features...")
    feats_train = extract_v28(train_series)
    data_train = feats_train.merge(train_labels, on='sample_id', how='inner')

    y_train = data_train['target_stable_mean']
    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X_train = data_train.drop(columns=[c for c in drop if c in data_train.columns])
    groups_train = data_train['batch_id']
    meta_train = data_train[['sample_id', 'batch_id']]

    ctrl_cols = [c for c in X_train.columns if c.startswith('ctrl_')]
    for cc in ctrl_cols:
        if X_train[cc].nunique() <= 1:
            continue
        X_train[f'{cc}_target_enc'] = add_target_encoding_cv(X_train, y_train, groups_train, cc)

    # ── Step 2: Prepare test features ──
    print("\n[2/5] Preparing test features...")
    X_test_raw, meta_test = prepare_features(extract_v28, test_series)

    # Target encoding for test
    for cc in ctrl_cols:
        enc_col = f'{cc}_target_enc'
        if enc_col in X_train.columns:
            train_means = y_train.groupby(X_train[cc]).mean()
            if cc in X_test_raw.columns:
                X_test_raw[enc_col] = X_test_raw[cc].map(train_means).fillna(y_train.mean())

    for c in X_train.columns:
        if c not in X_test_raw.columns:
            X_test_raw[c] = 0
    X_test = X_test_raw[X_train.columns]

    # ── Step 3: Generate ensemble predictions on test ──
    print("\n[3/5] Training ensemble & predicting test set...")
    ensemble_preds, lgb_preds, cb_preds = train_ensemble_and_predict(
        X_train, y_train, X_test, ctrl_cols
    )

    # ── Step 4: Select confident pseudo-labels ──
    print("\n[4/5] Selecting high-confidence pseudo-labels...")
    selected_idx, confidences = select_confident_samples(
        ensemble_preds, lgb_preds, cb_preds, meta_test,
        target_range=(12, 33), max_disagreement=2.0, max_samples=15
    )

    n_selected = len(selected_idx)
    print(f"  Selected {n_selected} pseudo-labeled batches (from {len(meta_test)} test batches)")

    if n_selected == 0:
        print("  ABORT: No confident samples found.")
        return

    # Show selected samples
    for i, idx in enumerate(selected_idx[:5]):
        print(f"    {meta_test.iloc[idx]['batch_id']}: "
              f"Ens={ensemble_preds[idx]:.3f}, "
              f"LGB={lgb_preds[idx]:.3f}, "
              f"CB={cb_preds[idx]:.3f}, "
              f"Conf={confidences[i] if len(confidences) > i else '?':.3f}")
    if n_selected > 5:
        print(f"    ... and {n_selected - 5} more")

    # Create pseudo-labeled dataset
    X_pseudo = X_test.iloc[selected_idx].copy().reset_index(drop=True)
    y_pseudo = pd.Series(ensemble_preds[selected_idx], name='target_stable_mean').reset_index(drop=True)
    # Create synthetic batch IDs for pseudo samples
    groups_pseudo = pd.Series([f'pseudo_{i}' for i in range(n_selected)], name='batch_id').reset_index(drop=True)

    # ── Step 5: Retrain with expanded data ──
    print(f"\n[5/5] Retraining with {len(X_train)}→{len(X_train)+n_selected} samples...")
    cv_mean, cv_std, folds, orig_only_mae, oof_all = run_cv_with_pseudo(
        X_train, y_train, groups_train,
        X_pseudo, y_pseudo, groups_pseudo
    )

    print(f"\n  Pseudo-Labeled CV MAE (all samples): {cv_mean:.5f} ± {cv_std:.5f}")
    print(f"  Pseudo-Labeled CV MAE (original only): {orig_only_mae:.5f}")
    for i, m in enumerate(folds):
        print(f"    Fold {i+1}: MAE = {m:.5f}")

    # ── Generate final submission ──
    # Retrain on full expanded set
    X_all = pd.concat([X_train, X_pseudo], ignore_index=True)
    y_all = pd.concat([y_train, y_pseudo], ignore_index=True)

    lgb_params = {
        'objective': 'regression_l1', 'metric': 'mae',
        'learning_rate': 0.03, 'num_leaves': 10, 'max_depth': 5,
        'min_data_in_leaf': 4, 'feature_fraction': 0.7,
        'bagging_fraction': 0.8, 'bagging_freq': 2,
        'lambda_l1': 0.05, 'lambda_l2': 0.2,
        'verbose': -1, 'n_estimators': 800, 'random_state': SEED,
    }
    model_final = lgb.LGBMRegressor(**lgb_params)
    model_final.fit(X_all, y_all)
    final_preds = model_final.predict(X_test)

    sub = meta_test.copy()
    sub['target_stable_mean'] = final_preds
    pred_dir = RUNS_DIR / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    sub.to_csv(pred_dir / "pseudo_label.csv", index=False)

    # Save config
    pseudo_cfg = {
        'n_pseudo_samples': n_selected,
        'selected_batch_ids': [str(meta_test.iloc[idx]['batch_id']) for idx in selected_idx],
        'pseudo_targets': [float(ensemble_preds[idx]) for idx in selected_idx],
        'cv_mae_all': float(cv_mean),
        'cv_mae_original_only': float(orig_only_mae),
        'fold_maes': [float(m) for m in folds],
    }
    json.dump(pseudo_cfg, open(RUNS_DIR / "pseudo_label_config.json", 'w'), indent=2)

    print(f"\n  Saved: runs/predictions/pseudo_label.csv")
    print(f"  Saved: runs/pseudo_label_config.json")

    # Baseline comparison
    print(f"\n{'='*60}")
    print(f"  Pseudo-Label Results:")
    print(f"  CV MAE (original samples only): {orig_only_mae:.5f}")
    print(f"  CV MAE (all samples incl. pseudo): {cv_mean:.5f}")
    print(f"  Pseudo samples added: {n_selected}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
