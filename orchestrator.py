"""
Orchestrator — multi-strategy evaluation + sandbox + CV + leaderboard.

Usage:
    python orchestrator.py              # Evaluate all strategies once
    python orchestrator.py --evolve 10  # (future) autonomous evolution
"""
import sys
import json
import importlib
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error

from config import (
    DATA_DIR, STRATEGIES_DIR, RUNS_DIR,
    FEATURE_LIMIT, MAX_NAN_RATIO, LGB_PARAMS, N_FOLDS, SEED,
    ENSEMBLE_TOP_N, LEAKAGE_COLS, set_seed,
)
from visualize import generate_all_charts

BEST_PARAMS_DIR = RUNS_DIR / "best_params"
BEST_PARAMS_DIR.mkdir(parents=True, exist_ok=True)

def load_best_params(strategy_name):
    """Load strategy-specific tuned params, fall back to defaults."""
    path = BEST_PARAMS_DIR / f"{strategy_name}.json"
    if path.exists():
        return json.loads(path.read_text()).get('params', {})
    return {}

BEST_MAE_FILE = RUNS_DIR / "best_mae.txt"
LEADERBOARD_FILE = RUNS_DIR / "leaderboard.json"


# ═══════════════════════════════════════════════════════════════════════
# Data
# ═══════════════════════════════════════════════════════════════════════
def load_data():
    train_series = pd.read_csv(DATA_DIR / "train_series.csv")
    train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")
    test_series = pd.read_csv(DATA_DIR / "test_series.csv")
    return train_series, train_labels, test_series


# ═══════════════════════════════════════════════════════════════════════
# Strategy discovery
# ═══════════════════════════════════════════════════════════════════════
def discover_strategies():
    """Scan strategies/ for *.py files, import each, return {name: module}."""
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
                strategies[name] = mod
                print(f"  [Discover] Loaded {name}")
        except Exception as e:
            print(f"  [Discover] SKIP {name}: {e}")
    return strategies


# ═══════════════════════════════════════════════════════════════════════
# Sandbox
# ═══════════════════════════════════════════════════════════════════════
def sandbox_test(module, train_series):
    """Simulate Private LB: truncation + noise. Returns (passed, message)."""
    try:
        extract_features = module.extract_features
    except Exception as e:
        return False, f"Import error: {e}"

    mock = train_series.copy()
    unique_batches = mock['batch_id'].unique()
    n_trunc = max(1, int(len(unique_batches) * 0.2))

    rng = np.random.RandomState(SEED)
    for batch in rng.choice(unique_batches, size=n_trunc, replace=False):
        idx = mock[mock['batch_id'] == batch].index
        if len(idx) < 4:
            continue
        cutoff = rng.randint(max(2, int(len(idx) * 0.15)),
                             max(3, int(len(idx) * 0.85)))
        mock.drop(idx[cutoff:], inplace=True)

    noise_cols = [c for c in mock.columns if 'spc_' in c or 'rate' in c.lower()]
    for col in noise_cols:
        if col in mock.columns:
            mask = rng.random(len(mock)) < 0.15
            mock.loc[mask, col] = np.nan

    try:
        feats = extract_features(mock)
    except Exception as e:
        return False, f"Sandbox crash: {e}"

    audit_cols = [c for c in feats.columns if c not in ('sample_id', 'batch_id')]
    numeric = feats[audit_cols].select_dtypes(include=np.number)
    if len(numeric.columns) == 0:
        return False, "No numeric features"

    nan_ratio = numeric.isna().mean().mean()
    inf_count = np.isinf(numeric).sum().sum()
    feat_count = len(audit_cols)

    if feat_count > FEATURE_LIMIT:
        return False, f"Feature count {feat_count} > {FEATURE_LIMIT}"
    if nan_ratio > MAX_NAN_RATIO:
        return False, f"NaN ratio {nan_ratio:.2%} > {MAX_NAN_RATIO:.2%}"
    if inf_count > 0:
        return False, f"{inf_count} Inf values"

    return True, f"PASS ({feat_count} features)"


# ═══════════════════════════════════════════════════════════════════════
# Data Augmentation
# ═══════════════════════════════════════════════════════════════════════
def augment_windows(train_series):
    """Generate additional training samples by truncating longer windows.

    Original: 4 windows per batch (5%, 10%, 20%, 35%) = 180 samples
    Augmented: extra intermediate truncations → ~315 samples
    """
    augmented = [train_series]
    rng = np.random.RandomState(SEED)

    for batch in train_series['batch_id'].unique():
        batch_df = train_series[train_series['batch_id'] == batch]
        full = batch_df[batch_df['window_pct'] == 35]
        if len(full) == 0:
            continue

        # Truncate 35% window at intermediate points
        n_full = len(full)
        for pct in [15, 25]:  # only 2 intermediate windows to avoid noise
            cutoff = int(n_full * pct / 35)
            if cutoff < 3:
                continue
            truncated = full.iloc[:cutoff].copy()
            truncated['window_pct'] = pct
            truncated['sample_id'] = f"{batch}_{pct}"
            augmented.append(truncated)

    return pd.concat(augmented, ignore_index=True)


# ═══════════════════════════════════════════════════════════════════════
# Target Encoding
# ═══════════════════════════════════════════════════════════════════════
def add_target_encoding_cv(X, y, groups, cat_col='ctrl_recipe'):
    """Out-of-fold target encoding. Returns new column values for all rows.

    For each fold, encode using ONLY training fold means → apply to val fold.
    This prevents data leakage.
    """
    enc = np.zeros(len(X))
    gkf = GroupKFold(n_splits=N_FOLDS)
    for tr, va in gkf.split(X, y, groups):
        tr_means = y.iloc[tr].groupby(X.iloc[tr][cat_col]).mean()
        enc[va] = X.iloc[va][cat_col].map(tr_means).fillna(y.mean())
    return enc


def add_target_encoding_full(X, y, cat_col='ctrl_recipe'):
    """Target encoding on full dataset (used for test set prediction)."""
    enc = y.groupby(X[cat_col]).mean()
    return X[cat_col].map(enc).fillna(y.mean())


# ═══════════════════════════════════════════════════════════════════════
# Stratified fold generation
# ═══════════════════════════════════════════════════════════════════════
def create_stratified_folds(groups, y, n_splits=N_FOLDS):
    """Assign each batch to a fold in round-robin order sorted by target.
    Ensures each fold has proportional representation of low/medium/high yield batches."""
    batch_targets = y.groupby(groups).mean()
    sorted_batches = batch_targets.sort_values().index.values
    fold_map = {batch: i % n_splits for i, batch in enumerate(sorted_batches)}
    sample_folds = np.array([fold_map[g] for g in groups])
    splits = []
    for fold in range(n_splits):
        va = np.where(sample_folds == fold)[0]
        tr = np.where(sample_folds != fold)[0]
        splits.append((tr, va))
    return splits


# ═══════════════════════════════════════════════════════════════════════
# Cross-validation
# ═══════════════════════════════════════════════════════════════════════
def run_cv(module, train_series, train_labels, strategy_name='', per_ctrl=False, use_log_target=False, stratified=False):
    """CV with optional per-control-type modeling.

    per_ctrl=True: trains 3 separate models (recipe/operator/apc), combines predictions.
    This directly addresses the #1 bottleneck: APC batches are easy, operator/recipe are hard.
    """
    extract_features = module.extract_features

    train_aug = train_series
    feats = extract_features(train_aug)
    data = feats.merge(train_labels, on='sample_id', how='inner')
    if data.empty:
        return 999, 0, {}, [999]*N_FOLDS, "Empty after merge"

    y = data['target_stable_mean']
    y_original = y.copy()
    if use_log_target:
        y = np.log(y + 1)
        print(f"    Using log(target+1) transform")

    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X = data.drop(columns=[c for c in drop if c in data.columns])
    X = X.drop(columns=[c for c in LEAKAGE_COLS if c in X.columns], errors='ignore')
    groups = data['batch_id']

    # Target encoding (use y_original for encoding, since encoding is on original scale)
    ctrl_cols = [c for c in X.columns if c.startswith('ctrl_')]
    for cc in ctrl_cols:
        if X[cc].nunique() <= 1:
            continue
        X[f'{cc}_target_enc'] = add_target_encoding_cv(X, y_original, groups, cc)
    if ctrl_cols:
        print(f"    + target encoding ({len(ctrl_cols)} columns)")

    params = dict(LGB_PARAMS)
    tuned_params_path = BEST_PARAMS_DIR / f"{strategy_name}.json"
    if tuned_params_path.exists():
        params.update(json.loads(tuned_params_path.read_text()).get('params', {}))

    if not per_ctrl or 'control_type' not in data.columns:
        # Original single-model approach
        if stratified:
            splits = create_stratified_folds(groups, y_original, N_FOLDS)
            print(f"    Using stratified CV (balanced target distribution per fold)")
        else:
            gkf = GroupKFold(n_splits=N_FOLDS)
            splits = list(gkf.split(X, y, groups))
        fold_maes = []
        fi_accum = np.zeros(X.shape[1])
        for fold, (tr, va) in enumerate(splits):
            X_tr, y_tr = X.iloc[tr], y.iloc[tr]
            X_va, y_va = X.iloc[va], y.iloc[va]
            model = lgb.LGBMRegressor(**params)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                      callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
            preds_raw = model.predict(X_va)
            if use_log_target:
                preds = np.exp(preds_raw) - 1
            else:
                preds = preds_raw
            mae = mean_absolute_error(y_original.iloc[va] if use_log_target else y_va,
                                      preds)
            fold_maes.append(mae)
            fi_accum += model.feature_importances_ / N_FOLDS
            if stratified:
                y_va_vals = y_original.iloc[va].values if use_log_target else y_va.values
                print(f"    Fold {fold+1} MAE: {mae:.5f}  target=[{y_va_vals.min():.1f}-{y_va_vals.max():.1f}]")
            else:
                print(f"    Fold {fold+1} MAE: {mae:.5f}")
        fi_dict = dict(zip(X.columns, fi_accum))
        silent = [k for k, v in fi_dict.items() if v == 0]
        return float(np.mean(fold_maes)), float(np.std(fold_maes)), fi_dict, fold_maes, \
               f"Silent: {len(silent)}/{len(fi_dict)}"

    # ── Per-control-type modeling ──
    ctrl_type = data['control_type'].values
    ctrl_types = np.unique(ctrl_type)
    all_preds = np.zeros(len(y))
    all_folds = []
    fi_accum = np.zeros(X.shape[1])
    n_models = 0

    for ct in ctrl_types:
        mask = ctrl_type == ct
        X_ct = X[mask].reset_index(drop=True)
        y_ct = y[mask].reset_index(drop=True)
        g_ct = groups[mask].reset_index(drop=True)
        n_batches = g_ct.nunique()

        if n_batches < 2:
            continue

        n_splits_ct = min(3, n_batches)
        gkf = GroupKFold(n_splits=n_splits_ct)

        for fold, (tr, va) in enumerate(gkf.split(X_ct, y_ct, g_ct)):
            X_tr, y_tr = X_ct.iloc[tr], y_ct.iloc[tr]
            X_va, y_va = X_ct.iloc[va], y_ct.iloc[va]

            model = lgb.LGBMRegressor(**params)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                      callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
            preds = model.predict(X_va)
            mae = mean_absolute_error(y_va, preds)
            all_folds.append(mae)

            # Map predictions back to original indices
            va_orig = np.where(mask)[0][va]
            all_preds[va_orig] = preds

            fi_accum += model.feature_importances_ / (n_splits_ct * len(ctrl_types))
            n_models += 1

        print(f"    {ct}: {n_batches} batches, {n_splits_ct}-fold")

    overall_mae = mean_absolute_error(y, all_preds)
    fold_maes = all_folds
    mean_mae = float(np.mean(fold_maes)) if fold_maes else 999
    std_mae = float(np.std(fold_maes)) if fold_maes else 0

    fi_dict = dict(zip(X.columns, fi_accum))
    silent = [k for k, v in fi_dict.items() if v == 0]

    return overall_mae, std_mae, fi_dict, fold_maes, \
           f"Per-ctrl ({len(ctrl_types)} models) | Silent: {len(silent)}/{len(fi_dict)}"


# ═══════════════════════════════════════════════════════════════════════
# Predictions
# ═══════════════════════════════════════════════════════════════════════
def generate_predictions(module, train_series, train_labels, test_series, use_log_target=False):
    """Train on full training set, predict test. Returns (pred_df, model)."""
    extract_features = module.extract_features

    train_feats = extract_features(train_series)
    test_feats = extract_features(test_series)

    data = train_feats.merge(train_labels, on='sample_id', how='inner')
    y = data['target_stable_mean']
    y_original = y.copy()
    if use_log_target:
        y = np.log(y + 1)

    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X = data.drop(columns=[c for c in drop if c in data.columns])
    X = X.drop(columns=[c for c in LEAKAGE_COLS if c in X.columns], errors='ignore')

    # Prepare test features first
    X_test = test_feats.drop(columns=[c for c in drop if c in test_feats.columns])
    X_test = X_test.drop(columns=[c for c in LEAKAGE_COLS if c in X_test.columns], errors='ignore')

    # Target encoding on all ctrl columns
    ctrl_cols = [c for c in X.columns if c.startswith('ctrl_')]
    for cc in ctrl_cols:
        if X[cc].nunique() <= 1:
            continue
        enc_col = f'{cc}_target_enc'
        train_means = y_original.groupby(X[cc]).mean()
        X[enc_col] = X[cc].map(train_means).fillna(y_original.mean())
        if cc in X_test.columns:
            X_test[enc_col] = X_test[cc].map(train_means).fillna(y_original.mean())

    gb_params = dict(LGB_PARAMS)
    # Use strategy-specific params from best_params/ directory if available
    global_best = RUNS_DIR / 'best_params.json'
    if global_best.exists():
        gb_params.update(json.loads(global_best.read_text()).get('params', {}))

    model = lgb.LGBMRegressor(**gb_params)
    model.fit(X, y)

    # Align columns
    for c in set(X.columns) - set(X_test.columns):
        X_test[c] = 0
    X_test = X_test[X.columns]

    preds_raw = model.predict(X_test)
    if use_log_target:
        preds = np.exp(preds_raw) - 1
    else:
        preds = preds_raw
    sub = test_feats[['sample_id']].copy()
    sub['target_stable_mean'] = preds

    return sub, model


# ═══════════════════════════════════════════════════════════════════════
# Run management
# ═══════════════════════════════════════════════════════════════════════
def create_run_dir():
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = RUNS_DIR / ts
    for sub in ['charts', 'sandbox', 'cv/per_fold', 'feature_importance',
                'predictions', 'models']:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    return run_dir


def save_json(data, path):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2, default=str)


def save_leaderboard_md(run_dir, results):
    lines = [
        "# Strategy Leaderboard — " + run_dir.name.replace('_', ' '),
        "",
        "| Rank | Strategy | CV MAE | ±Std | Features | Sandbox |",
        "|------|----------|--------|------|----------|---------|",
    ]
    for i, r in enumerate(results, 1):
        lines.append(
            f"| {i} | {r['name']} | {r['cv_mae']:.5f} | {r['cv_std']:.5f} "
            f"| {r.get('feature_count', '?')} | {r['sandbox_msg']} |"
        )
    with open(run_dir / "leaderboard.md", 'w') as f:
        f.write('\n'.join(lines))


def update_global_leaderboard(results):
    best = min(results, key=lambda r: r['cv_mae'])
    current_best = best['cv_mae']

    hist = []
    if LEADERBOARD_FILE.exists():
        with open(LEADERBOARD_FILE) as f:
            old = json.load(f)
        hist = old.get('history', [])

    hist.append({
        "run": datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        "best_mae": current_best,
        "best_strategy": best['name'],
        "n_strategies": len(results),
    })

    save_json({
        "updated": datetime.now().isoformat(),
        "best_mae_overall": min(h['best_mae'] for h in hist) if hist else current_best,
        "best_strategy_overall": best['name'],
        "history": hist,
    }, LEADERBOARD_FILE)

    # Update best_mae.txt
    old_best = 999.0
    if BEST_MAE_FILE.exists():
        old_best = float(BEST_MAE_FILE.read_text().strip())
    if current_best < old_best:
        BEST_MAE_FILE.write_text(str(current_best))


def ensemble_predictions(preds_list, weights=None):
    """Weighted average of predictions. If no weights, uses exponential MAE weighting."""
    if weights is None:
        weights = np.ones(len(preds_list)) / len(preds_list)
    w_sum = sum(weights)
    avg = preds_list[0].copy()
    avg['target_stable_mean'] = sum(
        w * p['target_stable_mean'].values for w, p in zip(weights, preds_list)
    ) / w_sum
    return avg


def compute_ensemble_weights(maes):
    """Exponential weighting: lower MAE → higher weight."""
    maes = np.array(maes)
    weights = np.exp(-maes / maes.mean())
    return weights / weights.sum()


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════
def main():
    args = sys.argv[1:]
    use_log_target = '--log-target' in args
    use_stratified = '--stratified' in args

    set_seed()
    print("=" * 60)
    print("  Drug Prophet — Orchestrator")
    if use_log_target:
        print("  Mode: log(target+1) transform")
    if use_stratified:
        print("  Mode: STRATIFIED CV (balanced folds)")
    print("=" * 60)

    # 1. Setup
    run_dir = create_run_dir()
    print(f"\n[Run] {run_dir.name}")

    # 2. Discover strategies
    print("\n[Discover] Scanning strategies/ ...")
    strategies = discover_strategies()
    if not strategies:
        print("[Error] No strategies found. Create at least one .py file in strategies/")
        sys.exit(1)

    # 3. Load data
    print("\n[Data] Loading ...")
    train_series, train_labels, test_series = load_data()
    print(f"  Train series: {train_series.shape}")
    print(f"  Train labels: {train_labels.shape}")
    print(f"  Test series:  {test_series.shape}")

    # 4. Evaluate each strategy
    results = []
    preds_all = {}

    for name, module in strategies.items():
        print(f"\n{'─'*40}")
        print(f"[{name}]")

        # Sandbox
        ok, msg = sandbox_test(module, train_series)
        print(f"  Sandbox: {msg}")
        save_json({"passed": ok, "message": msg},
                  run_dir / "sandbox" / f"{name}.json")

        if not ok:
            results.append({
                "name": name, "cv_mae": 999, "cv_std": 0,
                "sandbox_ok": False, "sandbox_msg": msg,
                "feature_count": 0, "fold_maes": [],
            })
            continue

        # CV
        try:
            cv_mae, cv_std, fi, folds, log = run_cv(module, train_series, train_labels, name, use_log_target=use_log_target, stratified=use_stratified)
        except Exception as e:
            print(f"  CV Error: {e}")
            traceback.print_exc()
            results.append({
                "name": name, "cv_mae": 999, "cv_std": 0,
                "sandbox_ok": True, "sandbox_msg": msg,
                "feature_count": 0, "fold_maes": [], "cv_error": str(e),
            })
            continue

        print(f"  CV MAE: {cv_mae:.5f} ± {cv_std:.5f}")

        # Feature importance
        sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)
        save_json({
            "top_20": sorted_fi[:20],
            "silent": [(k, v) for k, v in sorted_fi if v == 0],
        }, run_dir / "feature_importance" / f"{name}.json")

        # Per-fold
        save_json({"folds": folds, "mean": cv_mae, "std": cv_std},
                  run_dir / "cv" / "per_fold" / f"{name}.json")

        # Predictions
        try:
            sub, model = generate_predictions(module, train_series, train_labels, test_series, use_log_target=use_log_target)
            sub.to_csv(run_dir / "predictions" / f"{name}.csv", index=False)
            preds_all[name] = sub
        except Exception as e:
            print(f"  Prediction Error: {e}")

        results.append({
            "name": name, "cv_mae": cv_mae, "cv_std": cv_std,
            "sandbox_ok": True, "sandbox_msg": msg,
            "feature_count": len(fi), "fold_maes": folds,
            "top_3_features": sorted_fi[:3],
        })

    # 5. Leaderboard
    results.sort(key=lambda r: r['cv_mae'])
    save_leaderboard_md(run_dir, results)
    save_json({"results": results}, run_dir / "cv" / "summary.json")
    update_global_leaderboard(results)

    # 6. Ensemble & submission
    valid = [r for r in results if r['cv_mae'] < 900]
    if len(valid) >= 2:
        top_names = [r['name'] for r in valid[:ENSEMBLE_TOP_N]]
        top_preds = [preds_all[n] for n in top_names if n in preds_all]
        if len(top_preds) >= 2:
            weights = compute_ensemble_weights([r['cv_mae'] for r in valid[:len(top_preds)]])
            ens = ensemble_predictions(top_preds, weights)
            ens.to_csv(run_dir / "submission_ensemble.csv", index=False)
            w_str = ", ".join(f"{n}={w:.3f}" for n, w in zip(top_names, weights))
            print(f"\n[Ensemble] Weighted avg ({w_str}) → submission_ensemble.csv")

    if valid:
        best_name = valid[0]['name']
        if best_name in preds_all:
            preds_all[best_name].to_csv(run_dir / "submission_best.csv", index=False)
            print(f"[Best] {best_name} → submission_best.csv")

    # 7. Run info
    save_json({
        "run_id": run_dir.name,
        "timestamp": datetime.now().isoformat(),
        "strategies_discovered": len(strategies),
        "strategies_passed": sum(1 for r in results if r['sandbox_ok']),
        "best_strategy": valid[0]['name'] if valid else "N/A",
        "best_mae": valid[0]['cv_mae'] if valid else 999,
    }, run_dir / "run_info.json")

    # 8. Charts
    try:
        generate_all_charts(run_dir, results)
    except Exception as e:
        print(f"[Charts] Error: {e}")

    # 9. Summary
    print(f"\n{'='*60}")
    if valid:
        print(f"  Best: {valid[0]['name']}  MAE = {valid[0]['cv_mae']:.5f} ± {valid[0]['cv_std']:.5f}")
    print(f"  Run:  {run_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
