"""
Robust Strategy Evaluator — fixes all known vulnerabilities in the original orchestrator.

Fixes applied:
  1. Stratified CV (balanced target per fold) — eliminates "easy fold" bias
  2. Multi-seed evaluation (30+ seeds) — quantifies model variance
  3. Paired statistical tests — only claims "improvement" with p<0.05 + Cohen's d>0.5
  4. Nested stratified CV — gold-standard out-of-sample estimate
  5. Target encoding consistency — same folds for encoding and evaluation
  6. Prediction stability check — per-sample variance across seeds
  7. Regression-to-mean detector — warns if predictions are too narrow

Usage:
  python methodology/02_robust_evaluator.py                    # Evaluate all strategies
  python methodology/02_robust_evaluator.py --strategy v29     # Single strategy deep dive
  python methodology/02_robust_evaluator.py --compare v29 v28  # Head-to-head statistical test
  python methodology/02_robust_evaluator.py --submit v29       # Generate submission file
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from config import DATA_DIR, RUNS_DIR, SEED, N_FOLDS

warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════
# Core: Stratified fold generation
# ═══════════════════════════════════════════════════════════════════
def stratified_folds(groups, y, n_splits=N_FOLDS):
    """Assign each batch to a fold in round-robin order sorted by target mean.
    Ensures each fold has proportional low/medium/high yield representation."""
    batch_targets = y.groupby(groups).mean()
    sorted_batches = batch_targets.sort_values().index.values
    fold_map = {b: i % n_splits for i, b in enumerate(sorted_batches)}
    return np.array([fold_map[g] for g in groups])


# ═══════════════════════════════════════════════════════════════════
# Core: Target encoding (CV-consistent)
# ═══════════════════════════════════════════════════════════════════
def add_target_encoding_cv(X, y, fold_ids, n_splits=N_FOLDS):
    """Out-of-fold target encoding. fold_ids must match those used in CV."""
    new_cols = []
    for cc in [c for c in X.columns if c.startswith('ctrl_')]:
        if X[cc].nunique() <= 1:
            continue
        enc = np.zeros(len(X))
        for f in range(n_splits):
            tr_m = fold_ids != f
            va_m = fold_ids == f
            tr_means = y.iloc[tr_m].groupby(X.iloc[tr_m][cc]).mean()
            enc[va_m] = X.iloc[va_m][cc].map(tr_means).fillna(y.mean())
        col_name = f'{cc}_target_enc'
        X[col_name] = enc
        new_cols.append(col_name)
    return new_cols


# ═══════════════════════════════════════════════════════════════════
# Evaluation: Single strategy, stratified CV, one seed
# ═══════════════════════════════════════════════════════════════════
def evaluate_one(extract_fn, params, seed, train_series, train_labels,
                 return_folds=False):
    """Stratified CV with target encoding. Returns (mean_mae, fold_maes, n_features)."""
    feats = extract_fn(train_series)
    data = feats.merge(train_labels, on='sample_id', how='inner')
    if data.empty:
        return 999, [], 0

    y = data['target_stable_mean']
    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X = data.drop(columns=[c for c in drop if c in data.columns])
    groups = data['batch_id']

    folds = stratified_folds(groups, y)
    add_target_encoding_cv(X, y, folds)

    p = {**params, 'random_state': seed}
    maes = []
    for f in range(N_FOLDS):
        tr, va = folds != f, folds == f
        model = lgb.LGBMRegressor(**p)
        model.fit(X.iloc[tr], y.iloc[tr], eval_set=[(X.iloc[va], y.iloc[va])],
                  callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
        preds = model.predict(X.iloc[va])
        maes.append(mean_absolute_error(y.iloc[va], preds))

    result = (float(np.mean(maes)), maes, X.shape[1])
    if return_folds:
        result += (folds, X, y, groups)
    return result


# ═══════════════════════════════════════════════════════════════════
# Multi-seed evaluation with statistics
# ═══════════════════════════════════════════════════════════════════
def evaluate_multi_seed(extract_fn, params, n_seeds=30, label=''):
    """Run stratified CV across multiple seeds. Returns summary dict."""
    train_series = pd.read_csv(DATA_DIR / "train_series.csv")
    train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")

    rng = np.random.RandomState(SEED)
    seeds = rng.randint(1, 99999, n_seeds)

    all_maes = []
    for s in seeds:
        mae, _, n_feat = evaluate_one(extract_fn, params, s, train_series, train_labels)
        all_maes.append(mae)

    return {
        'label': label,
        'mean_mae': float(np.mean(all_maes)),
        'std_mae': float(np.std(all_maes)),
        'min_mae': float(np.min(all_maes)),
        'max_mae': float(np.max(all_maes)),
        'n_seeds': n_seeds,
        'n_features': n_feat,
        'all_maes': [float(x) for x in all_maes],
    }


# ═══════════════════════════════════════════════════════════════════
# Head-to-head statistical comparison
# ═══════════════════════════════════════════════════════════════════
def compare_two(fn_a, fn_b, name_a, name_b, params, n_seeds=50):
    """Paired statistical test between two strategies."""
    train_series = pd.read_csv(DATA_DIR / "train_series.csv")
    train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")

    rng = np.random.RandomState(SEED)
    seeds = rng.randint(1, 99999, n_seeds)

    maes_a, maes_b = [], []
    for s in seeds:
        ma, _, _ = evaluate_one(fn_a, params, s, train_series, train_labels)
        mb, _, _ = evaluate_one(fn_b, params, s, train_series, train_labels)
        maes_a.append(ma)
        maes_b.append(mb)

    diff = np.array(maes_a) - np.array(maes_b)
    t_stat, p_val = stats.ttest_1samp(diff, 0)
    pooled_std = np.sqrt((np.var(maes_a) + np.var(maes_b)) / 2)
    cohens_d = np.mean(diff) / pooled_std

    # Bootstrap CI
    rng_bs = np.random.RandomState(SEED)
    bs_diffs = [np.mean(rng_bs.choice(diff, len(diff), replace=True))
                for _ in range(10000)]
    ci_lo, ci_hi = np.percentile(bs_diffs, [2.5, 97.5])

    wins_a = int(np.sum(diff > 0))
    wins_b = int(np.sum(diff < 0))

    ci_excludes_zero = not (ci_lo <= 0 <= ci_hi)
    significant = p_val < 0.05 and abs(cohens_d) > 0.5 and ci_excludes_zero

    if significant:
        if np.mean(diff) > 0:
            verdict = f'{name_a} BETTER (mean diff={np.mean(diff):.4f})'
        else:
            verdict = f'{name_b} BETTER (mean diff={-np.mean(diff):.4f})'
    else:
        verdict = 'NO RELIABLE DIFFERENCE'

    return {
        'name_a': name_a, 'name_b': name_b,
        'mean_a': float(np.mean(maes_a)), 'std_a': float(np.std(maes_a)),
        'mean_b': float(np.mean(maes_b)), 'std_b': float(np.std(maes_b)),
        'mean_diff': float(np.mean(diff)),
        't_statistic': float(t_stat),
        'p_value': float(p_val),
        'cohens_d': float(cohens_d),
        'bootstrap_ci': [float(ci_lo), float(ci_hi)],
        'wins_a': wins_a, 'wins_b': wins_b,
        'significant': significant,
        'verdict': verdict,
    }


# ═══════════════════════════════════════════════════════════════════
# Nested stratified CV (gold standard)
# ═══════════════════════════════════════════════════════════════════
def nested_stratified_cv(extract_fn, params, outer_seeds=5):
    """Outer: stratified folds. Inner: standard GroupKFold. No tuning."""
    train_series = pd.read_csv(DATA_DIR / "train_series.csv")
    train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")

    feats = extract_fn(train_series)
    data = feats.merge(train_labels, on='sample_id', how='inner')
    y = data['target_stable_mean'].values
    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X = data.drop(columns=[c for c in drop if c in data.columns]).values
    groups = data['batch_id'].values
    unique_batches = np.unique(groups)
    batch_targets = {b: float(y[groups == b].mean()) for b in unique_batches}

    all_outer_maes = []
    rng = np.random.RandomState(SEED)

    for outer_seed in range(outer_seeds):
        sorted_b = sorted(batch_targets, key=batch_targets.get)
        noisy = np.array([batch_targets[b] + rng.normal(0, 0.5) for b in sorted_b])
        reordered = [b for _, b in sorted(zip(noisy, sorted_b))]
        fold_map = {b: i % N_FOLDS for i, b in enumerate(reordered)}
        outer_ids = np.array([fold_map[g] for g in groups])

        outer_maes = []
        for of in range(N_FOLDS):
            otr = outer_ids != of
            ova = outer_ids == of
            X_tr, y_tr = X[otr], y[otr]
            X_va, y_va = X[ova], y[ova]
            groups_tr = groups[otr]

            # Inner: standard GroupKFold for validation
            inner_n = min(4, len(np.unique(groups_tr)))
            gkf = GroupKFold(n_splits=inner_n)
            inner_maes = []
            for itr, iva in gkf.split(X_tr, y_tr, groups_tr):
                model = lgb.LGBMRegressor(**params)
                model.fit(X_tr[itr], y_tr[itr],
                          eval_set=[(X_tr[iva], y_tr[iva])],
                          callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
                inner_maes.append(mean_absolute_error(y_tr[iva], model.predict(X_tr[iva])))

            # Train on all inner data, evaluate on outer holdout
            model_outer = lgb.LGBMRegressor(**params)
            model_outer.fit(X_tr, y_tr)
            preds = model_outer.predict(X_va)
            outer_maes.append(mean_absolute_error(y_va, preds))

        all_outer_maes.append(np.mean(outer_maes))

    return float(np.mean(all_outer_maes)), float(np.std(all_outer_maes))


# ═══════════════════════════════════════════════════════════════════
# Prediction stability check
# ═══════════════════════════════════════════════════════════════════
def check_prediction_stability(extract_fn, params, n_seeds=10):
    """Generate test predictions across seeds, measure stability."""
    train_series = pd.read_csv(DATA_DIR / "train_series.csv")
    train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")
    test_series = pd.read_csv(DATA_DIR / "test_series.csv")

    train_feats = extract_fn(train_series)
    test_feats = extract_fn(test_series)

    train_data = train_feats.merge(train_labels, on='sample_id', how='inner')
    y_train = train_data['target_stable_mean']
    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X_train = train_data.drop(columns=[c for c in drop if c in train_data.columns])
    X_test = test_feats.drop(columns=[c for c in drop if c in test_feats.columns])

    # Target encoding on full training data
    for cc in [c for c in X_train.columns if c.startswith('ctrl_')]:
        if X_train[cc].nunique() <= 1: continue
        tr_means = y_train.groupby(X_train[cc]).mean()
        X_train[f'{cc}_target_enc'] = X_train[cc].map(tr_means).fillna(y_train.mean())
        if cc in X_test.columns:
            X_test[f'{cc}_target_enc'] = X_test[cc].map(tr_means).fillna(y_train.mean())

    for c in X_train.columns:
        if c not in X_test.columns:
            X_test[c] = 0
    X_test = X_test[X_train.columns]

    rng = np.random.RandomState(SEED)
    seeds = rng.randint(1, 99999, n_seeds)
    all_preds = []

    for s in seeds:
        p = {**params, 'random_state': s}
        m = lgb.LGBMRegressor(**p)
        m.fit(X_train, y_train)
        all_preds.append(m.predict(X_test))

    ens_preds = np.mean(all_preds, axis=0)
    per_sample_std = np.std(all_preds, axis=0)
    pred_range = ens_preds.max() - ens_preds.min()
    train_range = y_train.max() - y_train.min()
    range_ratio = pred_range / train_range

    return {
        'ensemble_mean': float(ens_preds.mean()),
        'ensemble_range': [float(ens_preds.min()), float(ens_preds.max())],
        'train_range': [float(y_train.min()), float(y_train.max())],
        'range_ratio': float(range_ratio),
        'mean_per_sample_std': float(per_sample_std.mean()),
        'max_per_sample_std': float(per_sample_std.max()),
        'regression_to_mean_warning': range_ratio < 0.3,
        'predictions': ens_preds,
        'sample_ids': test_feats['sample_id'].values,
    }


# ═══════════════════════════════════════════════════════════════════
# Generate submission
# ═══════════════════════════════════════════════════════════════════
def generate_submission(extract_fn, params, n_seeds=10, output_path=None):
    """Multi-seed ensemble submission file."""
    stab = check_prediction_stability(extract_fn, params, n_seeds=n_seeds)

    sub = pd.DataFrame({
        'sample_id': stab['sample_ids'],
        'target_stable_mean': stab['predictions'],
    })

    if output_path is None:
        output_path = RUNS_DIR / 'submission_robust.csv'
    sub.to_csv(output_path, index=False)

    print(f"\nSubmission saved: {output_path}")
    print(f"  Predictions: mean={stab['ensemble_mean']:.2f}, "
          f"range=[{stab['ensemble_range'][0]:.1f}, {stab['ensemble_range'][1]:.1f}]")
    print(f"  Per-sample std: mean={stab['mean_per_sample_std']:.3f}, "
          f"max={stab['max_per_sample_std']:.3f}")
    if stab['regression_to_mean_warning']:
        print(f"  [!] WARNING: Prediction range is only {stab['range_ratio']*100:.0f}% of training range!")
        print(f"      Model cannot predict extreme yields. Submission risk is HIGH.")
    return sub


# ═══════════════════════════════════════════════════════════════════
# Discovery: load all strategies
# ═══════════════════════════════════════════════════════════════════
def discover_strategies():
    import importlib
    STRATEGIES_DIR = Path(__file__).parent.parent / "strategies"
    strategies = {}
    for path in sorted(STRATEGIES_DIR.glob("*.py")):
        name = path.stem
        if name.startswith("_") or name.startswith("."):
            continue
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "extract_features"):
                strategies[name] = mod.extract_features
        except Exception:
            pass
    return strategies


# ═══════════════════════════════════════════════════════════════════
# Default params (conservative, no tuning)
# ═══════════════════════════════════════════════════════════════════
DEFAULT_PARAMS = {
    'objective': 'regression_l1', 'metric': 'mae',
    'learning_rate': 0.02, 'num_leaves': 15, 'min_data_in_leaf': 3,
    'feature_fraction': 0.7, 'bagging_fraction': 0.8, 'bagging_freq': 1,
    'lambda_l1': 0.1, 'lambda_l2': 0.1,
    'verbose': -1, 'n_estimators': 500, 'random_state': SEED,
}


# ═══════════════════════════════════════════════════════════════════
# Main CLI
# ═══════════════════════════════════════════════════════════════════
def main():
    args = sys.argv[1:]

    if '--strategy' in args:
        idx = args.index('--strategy')
        name = args[idx + 1]
        strategies = discover_strategies()
        if name not in strategies:
            print(f"Strategy '{name}' not found. Available: {list(strategies.keys())}")
            return
        fn = strategies[name]

        print(f"{'='*60}")
        print(f"  Deep Dive: {name}")
        print(f"{'='*60}")

        # Multi-seed eval
        print(f"\n[1] Multi-seed stratified CV (30 seeds)...")
        result = evaluate_multi_seed(fn, DEFAULT_PARAMS, n_seeds=30, label=name)
        print(f"    MAE: {result['mean_mae']:.4f} ± {result['std_mae']:.4f}")
        print(f"    Range: [{result['min_mae']:.4f}, {result['max_mae']:.4f}]")
        print(f"    Features: {result['n_features']}")

        # Nested CV
        print(f"\n[2] Nested stratified CV (5 outer seeds)...")
        nested_mean, nested_std = nested_stratified_cv(fn, DEFAULT_PARAMS, outer_seeds=5)
        print(f"    Nested MAE: {nested_mean:.4f} ± {nested_std:.4f}")
        print(f"    Gap (nested - stratified): {nested_mean - result['mean_mae']:+.4f}")

        # Prediction stability
        print(f"\n[3] Prediction stability (10 seeds)...")
        stab = check_prediction_stability(fn, DEFAULT_PARAMS, n_seeds=10)
        print(f"    Predictions: mean={stab['ensemble_mean']:.2f}, "
              f"range=[{stab['ensemble_range'][0]:.1f}, {stab['ensemble_range'][1]:.1f}]")
        print(f"    Train range: [{stab['train_range'][0]:.1f}, {stab['train_range'][1]:.1f}]")
        print(f"    Range ratio: {stab['range_ratio']:.2f}")
        print(f"    Per-sample std: {stab['mean_per_sample_std']:.3f}")
        if stab['regression_to_mean_warning']:
            print(f"    ⚠ REGRESSION TO MEAN — high submission risk")

        # Verdict
        print(f"\n[Verdict]")
        if result['mean_mae'] < 4.0 and result['std_mae'] < 0.08:
            print(f"  CV is competitive (<4.0) and stable (<0.08)")
        else:
            print(f"  CV: {result['mean_mae']:.2f} ± {result['std_mae']:.2f}")
        if not stab['regression_to_mean_warning']:
            print(f"  Prediction range is adequate")
        else:
            print(f"  ⚠ Prediction range too narrow — extreme yields will be missed")

    elif '--compare' in args:
        idx = args.index('--compare')
        name_a, name_b = args[idx + 1], args[idx + 2]
        strategies = discover_strategies()
        fn_a, fn_b = strategies[name_a], strategies[name_b]

        print(f"{'='*60}")
        print(f"  Head-to-Head: {name_a} vs {name_b}")
        print(f"{'='*60}")
        print(f"  Running 50-seed paired test...")

        result = compare_two(fn_a, fn_b, name_a, name_b, DEFAULT_PARAMS, n_seeds=50)

        print(f"\n  {name_a}: {result['mean_a']:.4f} ± {result['std_a']:.4f}")
        print(f"  {name_b}: {result['mean_b']:.4f} ± {result['std_b']:.4f}")
        print(f"  Mean diff: {result['mean_diff']:.5f}")
        print(f"  p-value: {result['p_value']:.6f}")
        print(f"  Cohen's d: {result['cohens_d']:.4f}")
        print(f"  Bootstrap 95% CI: {result['bootstrap_ci']}")
        print(f"  Wins: {name_a}={result['wins_a']}, {name_b}={result['wins_b']}")
        print(f"\n  >>> {result['verdict']} <<<")

    elif '--submit' in args:
        idx = args.index('--submit')
        name = args[idx + 1]
        strategies = discover_strategies()
        fn = strategies[name]

        print(f"{'='*60}")
        print(f"  Generating submission for: {name}")
        print(f"{'='*60}")
        generate_submission(fn, DEFAULT_PARAMS, n_seeds=10)

    else:
        # Default: evaluate all strategies (quick mode: 5 seeds each)
        print(f"{'='*60}")
        print(f"  Robust Evaluator — All Strategies (5 seeds each)")
        print(f"{'='*60}")
        strategies = discover_strategies()
        results = []
        for name, fn in strategies.items():
            try:
                r = evaluate_multi_seed(fn, DEFAULT_PARAMS, n_seeds=5, label=name)
                results.append(r)
                print(f"  {name:40s}: {r['mean_mae']:.4f} ± {r['std_mae']:.4f} "
                      f"[{r['n_features']} feat]")
            except Exception as e:
                print(f"  {name:40s}: ERROR — {e}")

        results.sort(key=lambda r: r['mean_mae'])
        print(f"\n{'='*60}")
        print(f"  Ranking (stratified CV, default params)")
        print(f"{'='*60}")
        for i, r in enumerate(results[:10]):
            print(f"  {i+1}. {r['label']:40s}: {r['mean_mae']:.4f} ± {r['std_mae']:.4f}")

        # Save
        out = RUNS_DIR / "robust_ranking.json"
        json.dump([{k: v for k, v in r.items() if k != 'all_maes'} for r in results],
                  open(out, 'w'), indent=2)
        print(f"\nSaved: {out}")


if __name__ == '__main__':
    main()
