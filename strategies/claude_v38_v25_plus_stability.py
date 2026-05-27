# Name: v38_v25_plus_stability
# Hypothesis: Under honest conservative params, v25 (77 feat) > v28 (67).
# v36 stability features also beat v28. Combine v25 + stability CV features
# under strong regularization to push past v25's 4.13.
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

        # ── v25 Physics Ratios ──
        has_Fh = 'Heating.water.flow.rate.Fh.L.h.' in group.columns
        has_Fc = 'Heating.cooling.water.flow.rate.Fc.L.h.' in group.columns
        has_DO = 'Dissolved.oxygen.concentration.DO2.mg.L.' in group.columns
        has_T = 'Temperature.T.K.' in group.columns
        has_Fb = 'Base.flow.rate.Fb.L.h.' in group.columns
        has_Fa = 'Acid.flow.rate.Fa.L.h.' in group.columns
        has_RPM = 'Agitator.RPM.RPM.RPM.' in group.columns
        has_OUR = 'Oxygen.Uptake.Rate.OUR..g.min...1...' in group.columns
        has_Fg = 'Aeration.rate.Fg.L.h.' in group.columns
        has_SF = 'Sugar.feed.rate.Fs.L.h.' in group.columns
        has_Oil = 'Oil.flow.Foil.L.hr.' in group.columns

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

        if has_RPM and has_DO:
            rpm = robust(group['Agitator.RPM.RPM.RPM.'].values)
            do_v2 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(rpm), len(do_v2))
            feat['rpm_per_do'] = np.mean(rpm[:ml]) / (np.mean(do_v2[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['rpm_per_do'] = 0.0

        if has_OUR and has_Fg:
            our_v = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            fg_v = robust(group['Aeration.rate.Fg.L.h.'].values)
            ml = min(len(our_v), len(fg_v))
            feat['our_per_aeration'] = np.mean(our_v[:ml]) / (np.mean(fg_v[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['our_per_aeration'] = 0.0

        if has_OUR and has_DO:
            our_v2 = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            do_v3 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(our_v2), len(do_v3))
            feat['our_per_do'] = np.mean(our_v2[:ml]) / (np.mean(do_v3[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['our_per_do'] = 0.0

        if has_SF and has_Fb:
            sf = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            fb2 = robust(group['Base.flow.rate.Fb.L.h.'].values)
            ml = min(len(sf), len(fb2))
            feat['feed_base_ratio'] = np.mean(sf[:ml]) / (np.mean(fb2[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['feed_base_ratio'] = 0.0

        if has_SF and has_DO:
            sf2 = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            do_v4 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(sf2), len(do_v4))
            feat['sugar_per_do'] = np.mean(sf2[:ml]) / (np.mean(do_v4[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['sugar_per_do'] = 0.0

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

        # ── NEW v38: Process stability CV features ──
        def cv_robust(values):
            v = robust(values)
            if len(v) > 1:
                m = np.mean(v)
                return np.std(v) / (abs(m) + 1e-8) if abs(m) > 1e-8 else 0.0
            return 0.0

        if has_DO:
            feat['do2_cv'] = cv_robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
        else:
            feat['do2_cv'] = 0.0

        pH_col = 'pH.pH.pH.'
        if pH_col in group.columns:
            feat['ph_cv'] = cv_robust(group[pH_col].values)
        else:
            feat['ph_cv'] = 0.0

        if has_OUR:
            feat['our_cv'] = cv_robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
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

    # v25's feature selection + stability CV features
    ROOT = Path(__file__).parent.parent
    ranking_path = ROOT / "runs" / "feature_ranking_10fold.json"
    if ranking_path.exists():
        ranking = json.load(open(ranking_path))
        v10_top = ranking.get("top_80", [])
    else:
        v10_top = []

    all_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]

    # v25 ratio features (7 bases)
    ratio_bases = ['heat_flow_net', 'temp_stability', 'our_per_aeration', 'our_per_do',
                   'feed_base_ratio', 'sugar_per_do', 'aa_mass_bal']
    # v38: also add stability CV features
    stability_bases = ['do2_cv', 'ph_cv', 'our_cv']

    selected = []

    # Add ratio features first (v25 approach)
    for base in ratio_bases:
        for suffix in ['_w35', '_w20', '_w10', '_w5', '_trend', '_max_change', '_early_late_diff']:
            col = f'{base}{suffix}'
            if col in all_feat_cols and col not in selected:
                selected.append(col)

    # Add stability CV features at best windows
    for base in stability_bases:
        for suffix in ['_w35', '_w20', '_trend']:
            col = f'{base}{suffix}'
            if col in all_feat_cols and col not in selected:
                selected.append(col)

    # Fill with v10 ranking
    for feat_name in v10_top:
        if feat_name in all_feat_cols and feat_name not in selected:
            selected.append(feat_name)
        if len(selected) >= 77:
            break

    if len(selected) < 77:
        for c in all_feat_cols:
            if c not in selected:
                selected.append(c)
                if len(selected) >= 77:
                    break

    selected = selected[:77]
    keep = ['sample_id', 'batch_id'] + selected
    features = features[[c for c in keep if c in features.columns]]

    final_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    print(f"  v38: {len(final_feat_cols)} feature columns (v25 + stability CV)")
    return features
