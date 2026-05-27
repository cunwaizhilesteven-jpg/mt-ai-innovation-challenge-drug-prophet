"""
Generate feature importance ranking using stratified CV.
V29 uses v10 ranking (from standard CV). This generates a new ranking
optimized for stratified CV, which should yield better feature selection.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
from config import DATA_DIR, RUNS_DIR, SEED, N_FOLDS
from strategies.claude_v28_lean70 import extract_features

train_series = pd.read_csv(DATA_DIR / "train_series.csv")
train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")

# Generate ALL features (v28 code without selection — we'll get all columns)
# Actually v28 always selects 67. Let me modify to get all features.
# Instead, use the extract_features but capture all columns before selection.

# Re-implement: extract all features without selection
import numpy as np
import pandas as pd

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
             'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.',
             'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']
Y_SP = 0.9

def robust(arr):
    a = arr.astype(float)
    a = a[~np.isnan(a) & ~np.isinf(a)]
    return a

print("Generating all features (no selection)...")
# Use v28's extract_features logic but skip the selection step
# We'll import and modify on the fly
import importlib.util
spec = importlib.util.spec_from_file_location("v28", Path("strategies/claude_v28_lean70.py"))
v28_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v28_mod)

# Get features BEFORE selection by patching
# Actually let's just use the full output and manually create ranking

# Simple approach: use v28 extract, then expand with metabolic features
# v28 already has 67 features selected. We need the full unselected feature set.

# Let's write a custom extract_all_features function
def extract_all_features(df):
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
            feat['raman_slope'] = np.polyfit(x, raman_arr, 1)[0] if np.std(x) > 0 and np.std(raman_arr) > 0 else 0.0
            feat['raman_pc1_pc2_ratio'] = raman_arr[0] / abs(raman_arr[1]) if len(raman_arr) >= 2 and raman_arr[1] != 0 else 0.0
            feat['raman_curvature'] = raman_arr[2] - 2*raman_arr[1] + raman_arr[0] if len(raman_arr) >= 3 else 0.0
            feat['raman_energy'] = np.sum(raman_arr**2)
            raman_snv = (raman_arr - np.mean(raman_arr)) / (np.std(raman_arr) + 1e-8)
            feat['aa_r_snv_slope'] = np.polyfit(x, raman_snv, 1)[0] if np.std(x) > 0 else 0.0
            feat['aa_r_snv_curve'] = raman_snv[2] - 2*raman_snv[1] + raman_snv[0] if len(raman_snv) >= 3 else 0.0
            feat['aa_r_snv_energy'] = np.sum(raman_snv**2)

        # Physics ratios (v28)
        has = {c: c in group.columns for c in [
            'Heating.water.flow.rate.Fh.L.h.', 'Heating.cooling.water.flow.rate.Fc.L.h.',
            'Dissolved.oxygen.concentration.DO2.mg.L.', 'Temperature.T.K.',
            'Base.flow.rate.Fb.L.h.', 'Acid.flow.rate.Fa.L.h.',
            'Agitator.RPM.RPM.RPM.', 'Oxygen.Uptake.Rate.OUR..g.min...1...',
            'Aeration.rate.Fg.L.h.', 'Sugar.feed.rate.Fs.L.h.', 'Oil.flow.Foil.L.hr.',
            'Carbon.evolution.rate.CER.g.h.', 'Generated.heat.Q.kJ.', 'pH.pH.pH.',
        ]}

        def cv_feat(vals):
            v = robust(vals)
            if len(v) > 1:
                m = np.mean(v)
                return np.std(v) / (abs(m) + 1e-8)
            return 0.0

        if has['Heating.water.flow.rate.Fh.L.h.'] and has['Heating.cooling.water.flow.rate.Fc.L.h.']:
            fh = robust(group['Heating.water.flow.rate.Fh.L.h.'].values)
            fc = robust(group['Heating.cooling.water.flow.rate.Fc.L.h.'].values)
            ml = min(len(fh), len(fc))
            feat['heat_flow_net'] = np.mean(fh[:ml] - fc[:ml]) if ml > 0 else 0.0
        else:
            feat['heat_flow_net'] = 0.0

        if has['Temperature.T.K.']:
            temp = robust(group['Temperature.T.K.'].values)
            feat['temp_stability'] = np.std(temp) / (abs(np.mean(temp)) + 1e-8) if len(temp) > 1 else 0.0
        else:
            feat['temp_stability'] = 0.0

        if has['Base.flow.rate.Fb.L.h.'] and has['Acid.flow.rate.Fa.L.h.']:
            fb = robust(group['Base.flow.rate.Fb.L.h.'].values)
            fa = robust(group['Acid.flow.rate.Fa.L.h.'].values)
            feat['base_acid_ratio'] = np.mean(fb) / (abs(np.mean(fa)) + 1e-8) if len(fb) > 0 and len(fa) > 0 else 0.0
        else:
            feat['base_acid_ratio'] = 0.0

        if has['Dissolved.oxygen.concentration.DO2.mg.L.'] and len(t) > 1:
            do_v = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            feat['do_consumption_rate'] = abs(np.polyfit(t[:len(do_v)], do_v, 1)[0]) if len(do_v) > 1 and np.std(t[:len(do_v)]) > 0 else 0.0
        else:
            feat['do_consumption_rate'] = 0.0

        if has['Agitator.RPM.RPM.RPM.'] and has['Dissolved.oxygen.concentration.DO2.mg.L.']:
            rpm = robust(group['Agitator.RPM.RPM.RPM.'].values)
            do_v2 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(rpm), len(do_v2))
            feat['rpm_per_do'] = np.mean(rpm[:ml]) / (np.mean(do_v2[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['rpm_per_do'] = 0.0

        if has['Oxygen.Uptake.Rate.OUR..g.min...1...'] and has['Aeration.rate.Fg.L.h.']:
            our_v = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            fg_v = robust(group['Aeration.rate.Fg.L.h.'].values)
            ml = min(len(our_v), len(fg_v))
            feat['our_per_aeration'] = np.mean(our_v[:ml]) / (np.mean(fg_v[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['our_per_aeration'] = 0.0

        if has['Oxygen.Uptake.Rate.OUR..g.min...1...'] and has['Dissolved.oxygen.concentration.DO2.mg.L.']:
            our_v2 = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            do_v3 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(our_v2), len(do_v3))
            feat['our_per_do'] = np.mean(our_v2[:ml]) / (np.mean(do_v3[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['our_per_do'] = 0.0

        if has['Sugar.feed.rate.Fs.L.h.'] and has['Base.flow.rate.Fb.L.h.']:
            sf = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            fb2 = robust(group['Base.flow.rate.Fb.L.h.'].values)
            ml = min(len(sf), len(fb2))
            feat['feed_base_ratio'] = np.mean(sf[:ml]) / (np.mean(fb2[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['feed_base_ratio'] = 0.0

        if has['Sugar.feed.rate.Fs.L.h.'] and has['Dissolved.oxygen.concentration.DO2.mg.L.']:
            sf2 = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            do_v4 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(sf2), len(do_v4))
            feat['sugar_per_do'] = np.mean(sf2[:ml]) / (np.mean(do_v4[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['sugar_per_do'] = 0.0

        if has['Sugar.feed.rate.Fs.L.h.']:
            sf = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            if len(sf) > 0:
                carbon_in = np.mean(sf) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(sf)
                if has['Oil.flow.Foil.L.hr.']:
                    oil = robust(group['Oil.flow.Foil.L.hr.'].values)
                    if len(oil) > 0:
                        carbon_in += np.mean(oil) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(oil)
                feat['aa_mass_bal'] = carbon_in * Y_SP
            else:
                feat['aa_mass_bal'] = 0.0
        else:
            feat['aa_mass_bal'] = 0.0

        # Metabolic ratios
        if has['Oxygen.Uptake.Rate.OUR..g.min...1...'] and has['Carbon.evolution.rate.CER.g.h.']:
            our_rq = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            cer_rq = robust(group['Carbon.evolution.rate.CER.g.h.'].values)
            ml = min(len(our_rq), len(cer_rq))
            feat['rq_our_cer'] = np.mean(our_rq[:ml]) / (np.mean(cer_rq[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['rq_our_cer'] = 0.0

        if has['Carbon.evolution.rate.CER.g.h.'] and has['Sugar.feed.rate.Fs.L.h.']:
            cer_y = robust(group['Carbon.evolution.rate.CER.g.h.'].values)
            sf_y = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            ml = min(len(cer_y), len(sf_y))
            feat['cer_per_sugar'] = np.mean(cer_y[:ml]) / (np.mean(sf_y[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['cer_per_sugar'] = 0.0

        if has['Generated.heat.Q.kJ.'] and has['Sugar.feed.rate.Fs.L.h.']:
            q_y = robust(group['Generated.heat.Q.kJ.'].values)
            sf_q = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            ml = min(len(q_y), len(sf_q))
            feat['heat_per_sugar'] = np.mean(q_y[:ml]) / (np.mean(sf_q[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['heat_per_sugar'] = 0.0

        # Stability CV features
        if has['Dissolved.oxygen.concentration.DO2.mg.L.']:
            feat['do2_cv'] = cv_feat(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
        else:
            feat['do2_cv'] = 0.0
        if has['pH.pH.pH.']:
            feat['ph_cv'] = cv_feat(group['pH.pH.pH.'].values)
        else:
            feat['ph_cv'] = 0.0
        if has['Oxygen.Uptake.Rate.OUR..g.min...1...']:
            feat['our_cv'] = cv_feat(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
        else:
            feat['our_cv'] = 0.0

        window_features.append(feat)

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

    return features

# Generate all features
all_feats = extract_all_features(train_series)
data = all_feats.merge(train_labels, on='sample_id', how='inner')
y = data['target_stable_mean']

drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
X = data.drop(columns=[c for c in drop if c in data.columns])
groups = data['batch_id']

# Stratified folds
batch_targets = y.groupby(groups).mean()
sorted_batches = batch_targets.sort_values().index.values
fold_map = {b: i % N_FOLDS for i, b in enumerate(sorted_batches)}
sample_folds = np.array([fold_map[g] for g in groups])

# Target encoding (stratified)
ctrl_cols = [c for c in X.columns if c.startswith('ctrl_')]
for cc in ctrl_cols:
    if X[cc].nunique() <= 1: continue
    enc = np.zeros(len(X))
    for f in range(N_FOLDS):
        tr_m = sample_folds != f
        tr_means = y.iloc[tr_m].groupby(X.iloc[tr_m][cc]).mean()
        va_m = sample_folds == f
        enc[va_m] = X.iloc[va_m][cc].map(tr_means).fillna(y.mean())
    X[f'{cc}_target_enc'] = enc

# Default params (no tuning)
params = {
    'objective': 'regression_l1', 'metric': 'mae',
    'learning_rate': 0.02, 'num_leaves': 15, 'min_data_in_leaf': 3,
    'feature_fraction': 0.7, 'bagging_fraction': 0.8, 'bagging_freq': 1,
    'lambda_l1': 0.1, 'lambda_l2': 0.1,
    'verbose': -1, 'n_estimators': 500, 'random_state': SEED,
}

# Accumulate feature importance across stratified folds
fi_accum = np.zeros(X.shape[1])
fold_maes = []

print(f"Total features: {X.shape[1]}")
print(f"Running stratified CV to get feature importance...")

for fold in range(N_FOLDS):
    tr = sample_folds != fold
    va = sample_folds == fold
    X_tr, y_tr = X.iloc[tr], y.iloc[tr]
    X_va, y_va = X.iloc[va], y.iloc[va]

    model = lgb.LGBMRegressor(**params)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
              callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
    preds = model.predict(X_va)
    mae = mean_absolute_error(y_va, preds)
    fold_maes.append(mae)
    fi_accum += model.feature_importances_ / N_FOLDS
    print(f"  Fold {fold+1} MAE: {mae:.4f}")

print(f"  Overall CV MAE: {np.mean(fold_maes):.4f} ± {np.std(fold_maes):.4f}")

# Rank features
fi_dict = dict(zip(X.columns, fi_accum))
sorted_fi = sorted(fi_dict.items(), key=lambda x: x[1], reverse=True)

# Save ranking
ranking = {
    "generated_by": "stratified_cv",
    "total_features": len(sorted_fi),
    "cv_mae": float(np.mean(fold_maes)),
    "top_80": [name for name, _ in sorted_fi[:80]],
    "top_100": [name for name, _ in sorted_fi[:100]],
    "full_ranking": [{"name": name, "importance": float(imp)} for name, imp in sorted_fi],
}
out_path = RUNS_DIR / "feature_ranking_stratified.json"
json.dump(ranking, open(out_path, 'w'), indent=2)

print(f"\nSaved stratified ranking to {out_path}")
print(f"\n=== Top 30 Features (Stratified CV) ===")
for i, (name, imp) in enumerate(sorted_fi[:30]):
    marker = " *** NEW" if name not in set() else ""
    print(f"  {i+1:2d}. {name}: {imp:.2f}")

# Compare with v10 ranking
v10_path = RUNS_DIR / "feature_ranking_10fold.json"
if v10_path.exists():
    v10 = json.load(open(v10_path))
    v10_set = set(v10["top_80"])
    strat_set = set(ranking["top_80"])
    new_in_top80 = strat_set - v10_set
    dropped_from_top80 = v10_set - strat_set
    print(f"\nNew in stratified top 80: {len(new_in_top80)}")
    for f in list(new_in_top80)[:15]:
        print(f"  + {f}")
    print(f"\nDropped from v10 top 80: {len(dropped_from_top80)}")
    for f in list(dropped_from_top80)[:15]:
        print(f"  - {f}")
