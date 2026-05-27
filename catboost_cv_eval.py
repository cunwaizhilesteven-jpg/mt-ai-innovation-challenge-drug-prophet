"""CatBoost vs LightGBM 分层 CV 对比评估。

CatBoost 的 Symmetric Trees 在小样本上自带强正则化，
预期在 45 batch 场景下泛化能力优于 LightGBM 的 Leaf-wise 生长。
"""
import sys
import json
import numpy as np
import pandas as pd
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
STRATEGIES_DIR = ROOT / "strategies"


def stratified_group_kfold(batch_ids, targets, n_splits=5, seed=42):
    """Create folds with balanced target distribution across groups."""
    unique_batches = np.unique(batch_ids)

    batch_targets = {}
    for b in unique_batches:
        mask = batch_ids == b
        batch_targets[b] = np.mean(targets[mask])

    all_targets = np.array(list(batch_targets.values()))
    quantiles = np.linspace(0, 100, n_splits + 1)
    bin_edges = np.percentile(all_targets, quantiles)
    bin_edges[-1] += 1

    batch_bins = {}
    for b, t in batch_targets.items():
        for i in range(n_splits):
            if bin_edges[i] <= t < bin_edges[i + 1]:
                batch_bins[b] = i
                break
        else:
            batch_bins[b] = n_splits - 1

    rng = np.random.RandomState(seed)
    fold_batches = [[] for _ in range(n_splits)]
    bin_queues = defaultdict(list)

    for b, bin_idx in batch_bins.items():
        bin_queues[bin_idx].append(b)

    for bin_idx in range(n_splits):
        batches_in_bin = bin_queues[bin_idx]
        rng.shuffle(batches_in_bin)
        for i, b in enumerate(batches_in_bin):
            fold_batches[i % n_splits].append(b)

    fold_indices = []
    for fold in range(n_splits):
        val_mask = np.isin(batch_ids, fold_batches[fold])
        val_idx = np.where(val_mask)[0]
        tr_idx = np.where(~val_mask)[0]
        fold_indices.append((tr_idx, val_idx))

    return fold_indices, fold_batches


def load_strategy(name):
    import importlib.util
    path = STRATEGIES_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def evaluate_catboost(name, df, labels, cb_params, n_folds=5, seed=42):
    """Run stratified GroupKFold CV with CatBoost."""
    from catboost import CatBoostRegressor

    mod = load_strategy(name)
    feats = mod.extract_features(df)
    data = feats.merge(labels, on='sample_id', how='inner')

    batch_ids = feats['batch_id'].values
    fc = [c for c in feats.columns if c not in ['sample_id', 'batch_id']]
    X = data[fc].values
    y = data['target_stable_mean'].values

    fold_indices, fold_batches = stratified_group_kfold(batch_ids, y, n_folds, seed)
    folds_mae = []
    importances = np.zeros(len(fc))

    for fold, (tr, va) in enumerate(fold_indices):
        model = CatBoostRegressor(**cb_params)
        model.fit(X[tr], y[tr], verbose=False)
        pred = model.predict(X[va])
        mae = np.mean(np.abs(pred - y[va]))
        folds_mae.append(mae)
        importances += model.feature_importances_ / n_folds

        val_batches = np.unique(batch_ids[va])
        val_targets = y[va]
        print(f"  Fold {fold + 1}: MAE={mae:.4f}  "
              f"batches={len(val_batches)}  target_std={np.std(val_targets):.1f}")

    cv_mae = np.mean(folds_mae)
    cv_std = np.std(folds_mae)
    return cv_mae, cv_std, folds_mae, importances, fc


def evaluate_lgb(name, df, labels, lgb_params, n_folds=5, seed=42):
    """Run stratified GroupKFold CV with LightGBM."""
    import lightgbm as lgb

    mod = load_strategy(name)
    feats = mod.extract_features(df)
    data = feats.merge(labels, on='sample_id', how='inner')

    batch_ids = feats['batch_id'].values
    fc = [c for c in feats.columns if c not in ['sample_id', 'batch_id']]
    X = data[fc].values
    y = data['target_stable_mean'].values

    fold_indices, fold_batches = stratified_group_kfold(batch_ids, y, n_folds, seed)
    folds_mae = []
    importances = np.zeros(len(fc))

    for fold, (tr, va) in enumerate(fold_indices):
        model = lgb.LGBMRegressor(**lgb_params)
        model.fit(X[tr], y[tr])
        pred = model.predict(X[va])
        mae = np.mean(np.abs(pred - y[va]))
        folds_mae.append(mae)
        importances += model.feature_importances_ / n_folds

        val_batches = np.unique(batch_ids[va])
        val_targets = y[va]
        print(f"  Fold {fold + 1}: MAE={mae:.4f}  "
              f"batches={len(val_batches)}  target_std={np.std(val_targets):.1f}")

    cv_mae = np.mean(folds_mae)
    cv_std = np.std(folds_mae)
    return cv_mae, cv_std, folds_mae, importances, fc


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true', help='Evaluate all strategies')
    parser.add_argument('--strategy', type=str, default=None, help='Single strategy name')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=600)
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.03)
    args = parser.parse_args()

    print("=" * 70)
    print("  CatBoost vs LightGBM — Stratified Group K-Fold Comparison")
    print("=" * 70)

    df = pd.read_csv(ROOT / "kaggle_upload" / "train_series.csv")
    labels = pd.read_csv(ROOT / "kaggle_upload" / "train_labels.csv")

    # CatBoost params (direction.md recommended)
    cb_params = {
        'iterations': args.iterations,
        'learning_rate': args.lr,
        'depth': args.depth,
        'loss_function': 'MAE',
        'random_seed': 42,
        'verbose': 0,
        'allow_writing_files': False,
    }

    # LightGBM params (from config.py)
    from config import LGB_PARAMS
    lgb_params = {k: v for k, v in LGB_PARAMS.items() if k not in ('verbose',)}
    lgb_params['verbose'] = -1
    lgb_params['random_state'] = 42

    print(f"\nCatBoost: iterations={cb_params['iterations']}, lr={cb_params['learning_rate']}, "
          f"depth={cb_params['depth']}")
    print(f"LightGBM: lr={lgb_params['learning_rate']}, num_leaves={lgb_params['num_leaves']}\n")

    if args.strategy:
        strategies = [args.strategy]
    elif args.all:
        strategies = sorted([
            p.stem for p in STRATEGIES_DIR.glob("*.py")
            if not p.stem.startswith("_") and p.stem != "claude_v1_baseline"
        ])
    else:
        strategies = [
            "claude_spectral_metabolic_physics",  # champion
            "claude_v10_10fold_selection",        # v10 (current best)
            "claude_v9_feature_selection",        # v9
            "claude_v15_mass_balance",
            "claude_v16_raman_snv",
        ]

    print(f"Evaluating {len(strategies)} strategies...\n")

    results = []
    for name in strategies:
        print(f"{'=' * 70}")
        print(f"[{name}]")
        print(f"{'=' * 70}")

        try:
            print("  [CatBoost]")
            cb_mae, cb_std, cb_folds, cb_imp, cb_cols = evaluate_catboost(
                name, df, labels, cb_params, args.folds)
            print(f"  => CV MAE: {cb_mae:.4f} ± {cb_std:.4f}  folds: {cb_folds}")

            print("  [LightGBM]")
            lgb_mae, lgb_std, lgb_folds, lgb_imp, lgb_cols = evaluate_lgb(
                name, df, labels, lgb_params, args.folds)
            print(f"  => CV MAE: {lgb_mae:.4f} ± {lgb_std:.4f}  folds: {lgb_folds}")

            delta = cb_mae - lgb_mae
            winner = "CatBoost" if delta < 0 else "LightGBM"
            print(f"  Δ = {delta:+.4f}  →  {winner} wins")
            results.append((name, cb_mae, cb_std, lgb_mae, lgb_std, delta))

            # Top 10 CatBoost features
            if len(cb_cols) > 0:
                top_idx = np.argsort(cb_imp)[::-1][:10]
                print(f"  CatBoost Top 10: {', '.join(cb_cols[i] for i in top_idx)}")

        except Exception as e:
            print(f"  => ERROR: {e}\n")
            import traceback
            traceback.print_exc()

    print(f"\n{'=' * 70}")
    print("  Final Summary")
    print(f"{'=' * 70}")
    print(f"{'Strategy':<40} {'CB MAE':>8} {'LGB MAE':>8} {'Δ':>8} {'Winner':>10}")
    print("-" * 70)
    for name, cb_mae, cb_std, lgb_mae, lgb_std, delta in sorted(results, key=lambda x: min(x[1], x[3])):
        winner = "CatBoost" if delta < 0 else "LightGBM"
        print(f"{name:<40} {cb_mae:8.4f} {lgb_mae:8.4f} {delta:+8.4f} {winner:>10}")

    # Best overall
    best_cb = min(results, key=lambda x: x[1])
    best_lgb = min(results, key=lambda x: x[3])
    print(f"\nBest CatBoost: {best_cb[0]} = {best_cb[1]:.4f}")
    print(f"Best LightGBM: {best_lgb[0]} = {best_lgb[3]:.4f}")


if __name__ == "__main__":
    main()
