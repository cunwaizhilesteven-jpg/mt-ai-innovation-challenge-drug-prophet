# Name: v51_stratified_selection
# Hypothesis: v29 uses v10 ranking (from standard CV model). Under stratified CV,
# feature importance may differ. Generate importance from v29's own features under
# stratified CV, then select top 52 from THIS ranking.
import pandas as pd
import numpy as np
import json
from pathlib import Path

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

def extract_features(df):
    # Pre-compute stratified feature importance (cached to file)
    ROOT = Path(__file__).parent.parent
    ranking_path = ROOT / "runs" / "feature_ranking_stratified_v29.json"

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

        # Physics ratios (identical to v29)
        has = {c: c in group.columns for c in [
            'Heating.water.flow.rate.Fh.L.h.', 'Heating.cooling.water.flow.rate.Fc.L.h.',
            'Dissolved.oxygen.concentration.DO2.mg.L.', 'Temperature.T.K.',
            'Base.flow.rate.Fb.L.h.', 'Acid.flow.rate.Fa.L.h.',
            'Agitator.RPM.RPM.RPM.', 'Oxygen.Uptake.Rate.OUR..g.min...1...',
            'Aeration.rate.Fg.L.h.', 'Sugar.feed.rate.Fs.L.h.', 'Oil.flow.Foil.L.hr.',
        ]}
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

    all_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]

    # Generate or load stratified ranking from v29's own features
    if not ranking_path.exists():
        _generate_stratified_ranking(features, all_feat_cols, ranking_path)

    if ranking_path.exists():
        rank = json.load(open(ranking_path))
        stratified_top = [x[0] for x in rank["top_features"]]
    else:
        # Fallback to v10
        v10_path = ROOT / "runs" / "feature_ranking_10fold.json"
        v10 = json.load(open(v10_path)) if v10_path.exists() else {"top_80": []}
        stratified_top = v10["top_80"]

    # Priority ratios (same as v29)
    priority_list = [
        'feed_base_ratio_w35', 'feed_base_ratio_trend',
        'our_per_do_w35', 'our_per_do_trend',
        'our_per_aeration_w35', 'our_per_aeration_trend',
        'aa_mass_bal_w35', 'aa_mass_bal_trend',
        'sugar_per_do_trend',
    ]

    selected = []
    for pf in priority_list:
        if pf in all_feat_cols and pf not in selected:
            selected.append(pf)

    # Fill with stratified ranking (instead of v10)
    for feat_name in stratified_top:
        if feat_name in all_feat_cols and feat_name not in selected:
            selected.append(feat_name)
        if len(selected) >= 52:
            break

    selected = selected[:52]
    keep = ['sample_id', 'batch_id'] + selected
    features = features[[c for c in keep if c in features.columns]]
    final_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    print(f"  v51: {len(final_cols)} feature columns (stratified ranking)")
    return features


def _generate_stratified_ranking(features, all_feat_cols, out_path):
    """One-time: generate stratified CV feature importance from v29 features."""
    import lightgbm as lgb
    from sklearn.metrics import mean_absolute_error
    from config import DATA_DIR, SEED

    train_labels = pd.read_csv(DATA_DIR / "train_labels.csv")
    data = features.merge(train_labels, on='sample_id', how='inner')
    y = data['target_stable_mean']
    drop = ['sample_id', 'batch_id', 'target_stable_mean', 'control_type']
    X = data[all_feat_cols]
    groups = data['batch_id']

    # Stratified folds
    batch_targets = y.groupby(groups).mean()
    sorted_b = batch_targets.sort_values().index.values
    fold_map = {b: i % 5 for i, b in enumerate(sorted_b)}
    sample_folds = np.array([fold_map[g] for g in groups])

    # Target encoding
    for cc in [c for c in X.columns if c.startswith('ctrl_')]:
        if X[cc].nunique() <= 1: continue
        enc = np.zeros(len(X))
        for f in range(5):
            tr_m = sample_folds != f
            tr_means = y.iloc[tr_m].groupby(X.iloc[tr_m][cc]).mean()
            enc[sample_folds == f] = X.iloc[sample_folds == f][cc].map(tr_means).fillna(y.mean())
        X[f'{cc}_target_enc'] = enc

    params = {
        'objective': 'regression_l1', 'metric': 'mae',
        'learning_rate': 0.02, 'num_leaves': 15, 'min_data_in_leaf': 3,
        'feature_fraction': 0.7, 'bagging_fraction': 0.8, 'bagging_freq': 1,
        'lambda_l1': 0.1, 'lambda_l2': 0.1,
        'verbose': -1, 'n_estimators': 500, 'random_state': SEED,
    }

    # Use post-encoding columns (includes target_enc)
    train_cols = list(X.columns)
    fi_accum = np.zeros(len(train_cols))
    for fold in range(5):
        tr = sample_folds != fold
        va = sample_folds == fold
        model = lgb.LGBMRegressor(**params)
        model.fit(X.iloc[tr], y.iloc[tr], eval_set=[(X.iloc[va], y.iloc[va])],
                  callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
        fi_accum += model.feature_importances_ / 5

    sorted_fi = sorted(zip(train_cols, fi_accum), key=lambda x: x[1], reverse=True)
    rank = {"top_features": [[name, float(imp)] for name, imp in sorted_fi]}
    json.dump(rank, open(out_path, 'w'))
    print(f"  Generated stratified ranking from {len(all_feat_cols)} features")
