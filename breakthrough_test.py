"""Test multiple breakthrough approaches simultaneously.

1. Per-control-type modeling (already coded in orchestrator, never activated)
2. New combined strategy (spectral + SNV + mass_bal + OUR/aeration)
3. Feature limit expansion with strong regularization
"""
import json, sys, warnings, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings('ignore')
ROOT = Path(__file__).parent

# Load data
print("Loading data...")
train_series = pd.read_csv(ROOT / "kaggle_upload" / "train_series.csv")
train_labels = pd.read_csv(ROOT / "kaggle_upload" / "train_labels.csv")

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
             'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.',
             'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']
Y_SP = 0.9

N_FOLDS = 5
SEED = 42

# Standard LGB params
LGB_PARAMS = {
    'objective': 'regression_l1', 'metric': 'mae',
    'learning_rate': 0.02, 'num_leaves': 15, 'min_data_in_leaf': 3,
    'feature_fraction': 0.7, 'bagging_fraction': 0.8, 'bagging_freq': 1,
    'lambda_l1': 0.1, 'lambda_l2': 0.1, 'verbose': -1, 'n_estimators': 500,
    'random_state': 42,
}

def robust(arr):
    a = arr.astype(float)
    a = a[~np.isnan(a) & ~np.isinf(a)]
    return a

# ── Strategy: Combined champion (spectral + SNV + mass_bal + OUR + feed_base) ──
def extract_features_combined(df):
    process_cols = [c for c in df.columns if c not in SKIP + LEAKAGE + REFERENCE and not c.startswith('spc_')]
    process_cols = [c for c in process_cols if c not in LEAKAGE and c not in REFERENCE]
    raman_cols = [c for c in df.columns if c.startswith('spc_')]

    grouped = df.groupby(['batch_id', 'window_pct'])
    window_features = []

    for (batch, window), group in grouped:
        feat = {'batch_id': batch, 'window_pct': window}
        t = group['t_rel'].values if 't_rel' in group.columns else np.arange(len(group))

        for col in process_cols:
            if col in group.columns:
                v = robust(group[col].values)
                feat[f'{col}__mean'] = np.mean(v) if len(v) > 0 else 0.0

        # Raman
        raman_vals = []
        for col in raman_cols:
            if col in group.columns:
                v = robust(group[col].values)
                mv = np.mean(v) if len(v) > 0 else 0.0
                feat[f'{col}__mean'] = mv
                raman_vals.append(mv)

        if len(raman_vals) > 0:
            raman_arr = np.array(raman_vals)
            x = np.arange(len(raman_arr))
            if np.std(x) > 0 and np.std(raman_arr) > 0:
                feat['raman_slope'] = np.polyfit(x, raman_arr, 1)[0]
            else:
                feat['raman_slope'] = 0.0
            if len(raman_arr) >= 2 and raman_arr[1] != 0:
                feat['raman_pc1_pc2_ratio'] = raman_arr[0] / abs(raman_arr[1])
            else:
                feat['raman_pc1_pc2_ratio'] = 0.0
            if len(raman_arr) >= 3:
                feat['raman_curvature'] = raman_arr[2] - 2*raman_arr[1] + raman_arr[0]
            else:
                feat['raman_curvature'] = 0.0
            feat['raman_energy'] = np.sum(raman_arr**2)

            # SNV normalization
            raman_snv = (raman_arr - np.mean(raman_arr)) / (np.std(raman_arr) + 1e-8)
            if np.std(x) > 0:
                feat['aa_r_snv_slope'] = np.polyfit(x, raman_snv, 1)[0]
            else:
                feat['aa_r_snv_slope'] = 0.0
            if len(raman_snv) >= 3:
                feat['aa_r_snv_curve'] = raman_snv[2] - 2*raman_snv[1] + raman_snv[0]
            else:
                feat['aa_r_snv_curve'] = 0.0
            feat['aa_r_snv_energy'] = np.sum(raman_snv**2)

        # Physics features
        has_Fh = 'Heating.water.flow.rate.Fh.L.h.' in group.columns
        has_Fc = 'Heating.cooling.water.flow.rate.Fc.L.h.' in group.columns
        has_DO = 'Dissolved.oxygen.concentration.DO2.mg.L.' in group.columns
        has_T = 'Temperature.T.K.' in group.columns

        if has_Fh and has_Fc:
            fh = robust(group['Heating.water.flow.rate.Fh.L.h.'].values)
            fc = robust(group['Heating.cooling.water.flow.rate.Fc.L.h.'].values)
            ml = min(len(fh), len(fc))
            feat['heat_flow_net'] = np.mean(fh[:ml] - fc[:ml]) if ml > 0 else 0.0
        else:
            feat['heat_flow_net'] = 0.0

        if has_T:
            temp = robust(group['Temperature.T.K.'].values)
            feat['temp_stability'] = np.std(temp) / (abs(np.mean(temp)) + 1e-8) if len(temp) > 1 else 0.0
        else:
            feat['temp_stability'] = 0.0

        has_Fb = 'Base.flow.rate.Fb.L.h.' in group.columns
        has_Fa = 'Acid.flow.rate.Fa.L.h.' in group.columns
        if has_Fb and has_Fa:
            fb = robust(group['Base.flow.rate.Fb.L.h.'].values)
            fa = robust(group['Acid.flow.rate.Fa.L.h.'].values)
            feat['base_acid_ratio'] = np.mean(fb) / (abs(np.mean(fa)) + 1e-8) if len(fb) > 0 and len(fa) > 0 else 0.0
        else:
            feat['base_acid_ratio'] = 0.0

        if has_DO and len(t) > 1:
            do_v = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            if len(do_v) > 1 and np.std(t[:len(do_v)]) > 0:
                feat['do_consumption_rate'] = abs(np.polyfit(t[:len(do_v)], do_v, 1)[0])
            else:
                feat['do_consumption_rate'] = 0.0
        else:
            feat['do_consumption_rate'] = 0.0

        has_RPM = 'Agitator.RPM.RPM.RPM.' in group.columns
        if has_RPM and has_DO:
            rpm = robust(group['Agitator.RPM.RPM.RPM.'].values)
            do_v2 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(rpm), len(do_v2))
            feat['rpm_per_do'] = np.mean(rpm[:ml]) / (np.mean(do_v2[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['rpm_per_do'] = 0.0

        has_OUR = 'Oxygen.Uptake.Rate.OUR..g.min...1...' in group.columns
        has_Fg = 'Aeration.rate.Fg.L.h.' in group.columns
        if has_OUR and has_Fg:
            our_v = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            fg_v = robust(group['Aeration.rate.Fg.L.h.'].values)
            ml = min(len(our_v), len(fg_v))
            feat['our_per_aeration'] = np.mean(our_v[:ml]) / (np.mean(fg_v[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['our_per_aeration'] = 0.0

        # Feed/Base ratio (from spectral_metabolic_physics)
        has_SF = 'Sugar.feed.rate.Fs.L.h.' in group.columns
        if has_SF and has_Fb:
            sf = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            fb2 = robust(group['Base.flow.rate.Fb.L.h.'].values)
            ml = min(len(sf), len(fb2))
            feat['feed_base_ratio'] = np.mean(sf[:ml]) / (np.mean(fb2[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['feed_base_ratio'] = 0.0

        # Mass balance
        has_Oil = 'Oil.flow.Foil.L.hr.' in group.columns
        if has_SF:
            sf = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            if len(sf) > 0:
                carbon_in = np.mean(sf) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(sf)
                if has_Oil:
                    oil = robust(group['Oil.flow.Foil.L.hr.'].values)
                    if len(oil) > 0:
                        carbon_in += np.mean(oil) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(oil)
                feat['aa_mass_bal'] = carbon_in * Y_SP
            else:
                feat['aa_mass_bal'] = 0.0
        else:
            feat['aa_mass_bal'] = 0.0

        # NEW: OUR/DO ratio (oxygen transfer efficiency)
        if has_OUR and has_DO:
            our_v2 = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            do_v3 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(our_v2), len(do_v3))
            feat['our_per_do'] = np.mean(our_v2[:ml]) / (np.mean(do_v3[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['our_per_do'] = 0.0

        # NEW: Sugar/DO ratio (substrate utilization vs oxygen)
        if has_SF and has_DO:
            sf2 = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            do_v4 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(sf2), len(do_v4))
            feat['sugar_per_do'] = np.mean(sf2[:ml]) / (np.mean(do_v4[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['sugar_per_do'] = 0.0

        window_features.append(feat)

    # Pivot to batch-level
    df_w = pd.DataFrame(window_features)
    base_names = [c for c in df_w.columns if c not in ['batch_id', 'window_pct']]

    results = []
    for batch in df_w['batch_id'].unique():
        bd = df_w[df_w['batch_id'] == batch]
        feat = {'batch_id': batch}

        def get_vals(col):
            vals = []
            for w in [5, 10, 20, 35]:
                wd = bd[bd['window_pct'] == w]
                if len(wd) > 0:
                    v = wd[col].values[0]
                    vals.append(v if not (np.isnan(v) or np.isinf(v)) else 0.0)
                else:
                    vals.append(0.0)
            return np.array(vals)

        for col in base_names:
            vals = get_vals(col)
            for i, w in enumerate([5, 10, 20, 35]):
                feat[f'{col}_w{w}'] = vals[i]
            if np.std(vals) > 1e-8:
                x = np.array([5, 10, 20, 35])
                if np.std(x) > 0 and np.std(vals) > 0:
                    feat[f'{col}_trend'] = np.polyfit(x, vals, 1)[0]
                else:
                    feat[f'{col}_trend'] = 0.0
                feat[f'{col}_max_change'] = np.max(np.abs(np.diff(vals))) if len(vals) > 1 else 0.0
                feat[f'{col}_early_late_diff'] = vals[-1] - vals[0]
            else:
                feat[f'{col}_trend'] = 0.0
                feat[f'{col}_max_change'] = 0.0
                feat[f'{col}_early_late_diff'] = 0.0
        results.append(feat)

    features = pd.DataFrame(results)
    fc = [c for c in features.columns if c not in ['batch_id']]
    features[fc] = features[fc].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e6, 1e6)

    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id', how='left')
    ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=['control_type'])

    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')

    # Use importance-based feature selection from v10 ranking
    ranking_path = ROOT / "runs" / "feature_ranking_10fold.json"
    if ranking_path.exists():
        ranking = json.load(open(ranking_path))
        top_feats = ranking.get("top_80", [])
    else:
        top_feats = [c for c in features.columns if c not in ['sample_id', 'batch_id']][:80]

    keep = ['sample_id', 'batch_id'] + [c for c in top_feats if c in features.columns]
    # Add any missing new features that aren't in the old ranking
    new_feat_cols = ['our_per_do', 'sugar_per_do', 'feed_base_ratio', 'aa_mass_bal']
    for nf in new_feat_cols:
        for suffix in ['_w5', '_w10', '_w20', '_w35', '_trend', '_max_change', '_early_late_diff']:
            col = f'{nf}{suffix}'
            if col in features.columns and col not in keep:
                keep.append(col)
    keep = keep[:82]  # Keep sample_id + batch_id + 80 features max
    features = features[[c for c in keep if c in features.columns]]
    return features


# ── Evaluation ─────────────────────────────────────────────────────────
def evaluate(name, features_df, labels, per_ctrl=False):
    """Run CV evaluation. Returns (mae, std, fold_maes, notes)."""
    data = features_df.merge(labels, on='sample_id', how='inner')
    if data.empty:
        return 999, 0, [], "Empty"

    y = data['target_stable_mean']
    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X = data.drop(columns=[c for c in drop if c in data.columns])
    X = X.drop(columns=[c for c in LEAKAGE if c in X.columns], errors='ignore')
    groups = data['batch_id']

    # Target encoding
    ctrl_cols = [c for c in X.columns if c.startswith('ctrl_')]
    for cc in ctrl_cols:
        if X[cc].nunique() <= 1:
            continue
        gkf_enc = GroupKFold(n_splits=N_FOLDS)
        enc = np.zeros(len(X))
        for tr, va in gkf_enc.split(X, y, groups):
            tr_means = y.iloc[tr].groupby(X.iloc[tr][cc]).mean()
            enc[va] = X.iloc[va][cc].map(tr_means).fillna(y.mean())
        X[f'{cc}_target_enc'] = enc

    n_feat = len([c for c in X.columns if c not in ['sample_id', 'batch_id']])

    # Get control_type from original data (features already have it one-hot encoded)
    ctrl_info = train_series[['batch_id', 'control_type']].drop_duplicates()
    data_with_ctrl = data.merge(ctrl_info, on='batch_id', how='left')
    ctrl_type_arr = data_with_ctrl['control_type'].values

    if not per_ctrl:
        # Standard CV
        gkf = GroupKFold(n_splits=N_FOLDS)
        fold_maes = []
        for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
            X_tr, y_tr = X.iloc[tr], y.iloc[tr]
            X_va, y_va = X.iloc[va], y.iloc[va]
            model = lgb.LGBMRegressor(**LGB_PARAMS)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                      callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
            preds = model.predict(X_va)
            mae = mean_absolute_error(y_va, preds)
            fold_maes.append(mae)
        note = f"Standard CV, {n_feat} features"
    else:
        # Per-control-type CV
        ctrl_types = np.unique(ctrl_type_arr)
        all_preds = np.zeros(len(y))
        all_folds = []

        for ct in ctrl_types:
            mask = ctrl_type_arr == ct
            if mask.sum() < 2:
                continue
            X_ct = X[mask].reset_index(drop=True)
            y_ct = y[mask].reset_index(drop=True)
            g_ct = groups[mask].reset_index(drop=True)
            n_batches = g_ct.nunique()

            if n_batches < 2:
                continue

            n_splits_ct = min(3, n_batches)
            gkf = GroupKFold(n_splits=n_splits_ct)

            for tr, va in gkf.split(X_ct, y_ct, g_ct):
                model = lgb.LGBMRegressor(**LGB_PARAMS)
                model.fit(X_ct.iloc[tr], y_ct.iloc[tr],
                          eval_set=[(X_ct.iloc[va], y_ct.iloc[va])],
                          callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
                preds = model.predict(X_ct.iloc[va])
                mae = mean_absolute_error(y_ct.iloc[va], preds)
                all_folds.append(mae)
                va_orig = np.where(mask)[0][va]
                all_preds[va_orig] = preds

        overall_mae = mean_absolute_error(y, all_preds)
        fold_maes = all_folds
        note = f"Per-ctrl ({len(ctrl_types)} models), {n_feat} features"

    return float(np.mean(fold_maes)), float(np.std(fold_maes)), fold_maes, note


# ── Main ───────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  BREAKTHROUGH TEST SUITE")
print("="*55)

# Generate combined features once
print("\n[1] Generating combined features...")
t0 = time.time()
feats_combined = extract_features_combined(train_series)
print(f"    Generated {feats_combined.shape[1]} columns in {time.time()-t0:.1f}s")

# Use existing strategies
print("\n[2] Loading existing strategy features...")
import importlib.util

strategies_to_test = {
    'spectral_metabolic_physics': None,
    'v23_evolved': None,
    'v10_10fold_selection': None,
    'combined_new': feats_combined,
}

# Load existing strategy features
for strat_name in ['claude_spectral_metabolic_physics', 'claude_v23_evolved', 'claude_v10_10fold_selection']:
    try:
        path = ROOT / "strategies" / f"{strat_name}.py"
        spec = importlib.util.spec_from_file_location(strat_name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        key = strat_name.replace('claude_', '')
        strategies_to_test[key] = mod.extract_features(train_series)
        print(f"    Loaded {strat_name}: {strategies_to_test[key].shape[1]} cols")
    except Exception as e:
        print(f"    FAILED {strat_name}: {e}")

# Run tests
print("\n[3] Running evaluations...\n")
results = []

for name, feats in strategies_to_test.items():
    if feats is None:
        continue

    # Standard CV
    mae, std, folds, note = evaluate(name, feats, train_labels, per_ctrl=False)
    results.append({
        'name': f'{name} (std)', 'mae': mae, 'std': std, 'folds': folds, 'note': note,
    })
    print(f"  {name:40s} | STD  CV: {mae:.4f} ± {std:.4f}  | {note}")

    # Per-ctrl CV
    if 'control_type' in feats.columns or True:  # Always try
        pass  # We'll do per-ctrl below

# Also test per-ctrl on the best strategies
print("\n[4] Per-control-type tests...\n")
for name, feats in strategies_to_test.items():
    if feats is None:
        continue

    mae, std, folds, note = evaluate(name, feats, train_labels, per_ctrl=True)
    results.append({
        'name': f'{name} (per-ctrl)', 'mae': mae, 'std': std, 'folds': folds, 'note': note,
    })
    print(f"  {name:40s} | PCTRL CV: {mae:.4f} ± {std:.4f}  | {note}")

# Sort and display
results.sort(key=lambda r: r['mae'])
print(f"\n{'='*55}")
print(f"  FINAL RANKING")
print(f"{'='*55}")
for i, r in enumerate(results):
    print(f"  {i+1}. {r['name']:45s}  MAE={r['mae']:.4f} ± {r['std']:.4f}  | {r['note']}")

print("\nDone!")
