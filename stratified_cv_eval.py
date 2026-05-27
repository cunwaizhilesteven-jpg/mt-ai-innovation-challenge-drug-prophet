"""Stratified Group K-Fold evaluation — independent of orchestrator.

Standard GroupKFold can produce folds with highly uneven target distributions
(e.g., Fold 4 std=2.6 vs Fold 5 std=7.6). Stratified grouping bins the target
and ensures each fold gets a balanced mix of low/medium/high target batches,
providing a more stable CV estimate.

Usage:
    python stratified_cv_eval.py           # Compare champion vs v12
    python stratified_cv_eval.py --all     # Evaluate all strategies
"""
import sys
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
STRATEGIES_DIR = ROOT / "strategies"


def stratified_group_kfold(batch_ids, targets, n_splits=5, seed=42):
    """Create folds with balanced target distribution across groups.

    Bins continuous target into n_splits quantile bins, then allocates
    complete batches to folds ensuring each bin is evenly represented.
    """
    unique_batches = np.unique(batch_ids)
    n_batches = len(unique_batches)

    # Compute per-batch mean target
    batch_targets = {}
    for b in unique_batches:
        mask = batch_ids == b
        batch_targets[b] = np.mean(targets[mask])

    # Bin targets into n_splits strata
    all_targets = np.array(list(batch_targets.values()))
    quantiles = np.linspace(0, 100, n_splits + 1)
    bin_edges = np.percentile(all_targets, quantiles)
    bin_edges[-1] += 1  # ensure max is included

    batch_bins = {}
    for b, t in batch_targets.items():
        for i in range(n_splits):
            if bin_edges[i] <= t < bin_edges[i + 1]:
                batch_bins[b] = i
                break
        else:
            batch_bins[b] = n_splits - 1

    # Distribute batches to folds, balancing bins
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

    # Build fold indices
    fold_indices = []
    for fold in range(n_splits):
        val_mask = np.isin(batch_ids, fold_batches[fold])
        val_idx = np.where(val_mask)[0]
        tr_idx = np.where(~val_mask)[0]
        fold_indices.append((tr_idx, val_idx))

    return fold_indices, fold_batches


def load_strategy(name):
    """Import a strategy module by name."""
    import importlib.util
    path = STRATEGIES_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def evaluate(name, df, labels, lgb_params, n_folds=5, seed=42):
    """Run stratified GroupKFold CV for one strategy."""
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
    return cv_mae, cv_std, folds_mae


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true', help='Evaluate all strategies')
    parser.add_argument('--folds', type=int, default=5)
    args = parser.parse_args()

    print("=" * 60)
    print(f"  Stratified Group K-Fold Evaluation ({args.folds}-Fold)")
    print("=" * 60)

    # Load data
    df = pd.read_csv(ROOT / "kaggle_upload" / "train_series.csv")
    labels = pd.read_csv(ROOT / "kaggle_upload" / "train_labels.csv")

    # LGB params from config
    from config import LGB_PARAMS
    params = {k: v for k, v in LGB_PARAMS.items() if k not in ('verbose',)}

    if args.all:
        strategies = sorted([
            p.stem for p in STRATEGIES_DIR.glob("*.py")
            if not p.stem.startswith("_")
        ])
    else:
        strategies = [
            "claude_spectral_metabolic_physics",
            "claude_v12_rfe10",
            "claude_v10_10fold_selection",
            "claude_v15_mass_balance",
        ]

    print(f"\nEvaluating {len(strategies)} strategies...\n")

    results = []
    for name in strategies:
        print(f"[{name}]")
        try:
            mae, std, folds = evaluate(name, df, labels, params, args.folds)
            results.append((name, mae, std))
            print(f"  => CV MAE: {mae:.4f} ± {std:.4f}\n")
        except Exception as e:
            print(f"  => ERROR: {e}\n")

    # Rank
    results.sort(key=lambda x: x[1])
    print("=" * 60)
    print("  Final Ranking (Stratified)")
    print("=" * 60)
    for i, (name, mae, std) in enumerate(results):
        print(f"  {i + 1}. {name}: {mae:.4f} ± {std:.4f}")


if __name__ == "__main__":
    main()
