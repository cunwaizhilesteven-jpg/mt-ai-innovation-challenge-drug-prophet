# Name: v27_spectral_enriched
# Hypothesis: Spectral's alphabetical truncation works well. Fix bugs, add enriched ratio features
# (OUR/DO, Sugar/DO, mass_bal, SNV), inject them at front, keep 80 total via alphabetical truncation.
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']
Y_SP = 0.9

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
                vals = group[col].values
                vals = vals[~np.isnan(vals) & ~np.isinf(vals)]
                feat[f'{col}__mean'] = np.mean(vals) if len(vals) > 0 else 0.0

        raman_vals = []
        for col in raman_cols:
            if col in group.columns:
                vals = group[col].values
                vals = vals[~np.isnan(vals) & ~np.isinf(vals)]
                mv = np.mean(vals) if len(vals) > 0 else 0.0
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

        # FIXED physics
        Fh_col = 'Heating.water.flow.rate.Fh.L.h.'
        Fc_col = 'Heating.cooling.water.flow.rate.Fc.L.h.'
        DO_col = 'Dissolved.oxygen.concentration.DO2.mg.L.'
        T_col = 'Temperature.T.K.'

        Fh = group[Fh_col].values if Fh_col in group.columns else np.array([])
        Fc = group[Fc_col].values if Fc_col in group.columns else np.array([])
        T = group[T_col].values if T_col in group.columns else np.array([])
        if len(Fh) > 0: Fh = Fh[~np.isnan(Fh) & ~np.isinf(Fh)]
        if len(Fc) > 0: Fc = Fc[~np.isnan(Fc) & ~np.isinf(Fc)]
        if len(T) > 0: T = T[~np.isnan(T) & ~np.isinf(T)]

        if len(Fh) > 0 and len(Fc) > 0:
            ml = min(len(Fh), len(Fc))
            feat['heat_flow_net'] = np.mean(Fh[:ml] - Fc[:ml]) if ml > 0 else 0.0
        else:
            feat['heat_flow_net'] = 0.0

        if len(T) > 0 and np.mean(T) != 0:
            feat['temp_stability'] = np.std(T) / abs(np.mean(T))
        else:
            feat['temp_stability'] = 0.0

        Fb = group['Base.flow.rate.Fb.L.h.'].values if 'Base.flow.rate.Fb.L.h.' in group.columns else np.array([])
        Fa = group['Acid.flow.rate.Fa.L.h.'].values if 'Acid.flow.rate.Fa.L.h.' in group.columns else np.array([])
        DO = group[DO_col].values if DO_col in group.columns else np.array([])
        if len(Fb) > 0: Fb = Fb[~np.isnan(Fb) & ~np.isinf(Fb)]
        if len(Fa) > 0: Fa = Fa[~np.isnan(Fa) & ~np.isinf(Fa)]
        if len(DO) > 0: DO = DO[~np.isnan(DO) & ~np.isinf(DO)]

        if len(Fb) > 0 and len(Fa) > 0:
            feat['base_acid_ratio'] = np.mean(Fb) / (abs(np.mean(Fa)) + 1e-8) if len(Fb) > 0 and len(Fa) > 0 else 0.0
        else:
            feat['base_acid_ratio'] = 0.0

        if len(DO) > 0 and len(t) > 1 and np.std(t) > 0:
            feat['do_consumption_rate'] = abs(np.polyfit(t[:len(DO)], DO, 1)[0])
        else:
            feat['do_consumption_rate'] = 0.0

        RPM = group['Agitator.RPM.RPM.RPM.'].values if 'Agitator.RPM.RPM.RPM.' in group.columns else np.array([])
        if len(RPM) > 0: RPM = RPM[~np.isnan(RPM) & ~np.isinf(RPM)]
        if len(RPM) > 0 and len(DO) > 0:
            ml = min(len(RPM), len(DO))
            feat['rpm_per_do'] = np.mean(RPM[:ml]) / (np.mean(DO[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['rpm_per_do'] = 0.0

        OUR = group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values if 'Oxygen.Uptake.Rate.OUR..g.min...1...' in group.columns else np.array([])
        Fg = group['Aeration.rate.Fg.L.h.'].values if 'Aeration.rate.Fg.L.h.' in group.columns else np.array([])
        if len(OUR) > 0: OUR = OUR[~np.isnan(OUR) & ~np.isinf(OUR)]
        if len(Fg) > 0: Fg = Fg[~np.isnan(Fg) & ~np.isinf(Fg)]

        if len(OUR) > 0 and len(Fg) > 0:
            ml = min(len(OUR), len(Fg))
            feat['our_per_aeration'] = np.mean(OUR[:ml]) / (np.mean(Fg[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['our_per_aeration'] = 0.0

        if len(OUR) > 0 and len(DO) > 0:
            ml = min(len(OUR), len(DO))
            feat['our_per_do'] = np.mean(OUR[:ml]) / (np.mean(DO[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['our_per_do'] = 0.0

        Fs = group['Sugar.feed.rate.Fs.L.h.'].values if 'Sugar.feed.rate.Fs.L.h.' in group.columns else np.array([])
        if len(Fs) > 0: Fs = Fs[~np.isnan(Fs) & ~np.isinf(Fs)]

        if len(Fs) > 0 and len(Fb) > 0:
            ml = min(len(Fs), len(Fb))
            feat['feed_base_ratio'] = np.mean(Fs[:ml]) / (np.mean(Fb[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['feed_base_ratio'] = 0.0

        if len(Fs) > 0 and len(DO) > 0:
            ml = min(len(Fs), len(DO))
            feat['sugar_per_do'] = np.mean(Fs[:ml]) / (np.mean(DO[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['sugar_per_do'] = 0.0

        Oil = group['Oil.flow.Foil.L.hr.'].values if 'Oil.flow.Foil.L.hr.' in group.columns else np.array([])
        if len(Fs) > 0:
            carbon_in = np.mean(Fs) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(Fs)
            if len(Oil) > 0:
                Oil = Oil[~np.isnan(Oil) & ~np.isinf(Oil)]
                if len(Oil) > 0:
                    carbon_in += np.mean(Oil) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(Oil)
            feat['aa_mass_bal'] = carbon_in * Y_SP
        else:
            feat['aa_mass_bal'] = 0.0

        window_features.append(feat)

    df_window = pd.DataFrame(window_features)

    batch_features_list = []
    for batch in df_window['batch_id'].unique():
        batch_data = df_window[df_window['batch_id'] == batch]
        feat = {'batch_id': batch}

        for col in df_window.columns:
            if col not in ['batch_id', 'window_pct']:
                for w in [5, 10, 20, 35]:
                    w_data = batch_data[batch_data['window_pct'] == w]
                    if len(w_data) > 0:
                        val = w_data[col].values[0]
                        feat[f'{col}_w{w}'] = val if not (np.isnan(val) or np.isinf(val)) else 0.0
                    else:
                        feat[f'{col}_w{w}'] = 0.0

                vals = np.array([batch_data[batch_data['window_pct'] == w][col].values[0]
                                if len(batch_data[batch_data['window_pct'] == w]) > 0 else 0.0
                                for w in [5, 10, 20, 35]])
                if len(vals) > 1 and not np.all(vals == 0):
                    x = np.array([5, 10, 20, 35])
                    if np.std(x) > 0 and np.std(vals) > 0:
                        feat[f'{col}_trend'] = np.polyfit(x, vals, 1)[0]
                    else:
                        feat[f'{col}_trend'] = 0.0
                    feat[f'{col}_early_late_diff'] = vals[-1] - vals[0]
                    feat[f'{col}_max_change'] = np.max(np.abs(np.diff(vals))) if len(vals) > 1 else 0.0
                else:
                    feat[f'{col}_trend'] = 0.0
                    feat[f'{col}_early_late_diff'] = 0.0
                    feat[f'{col}_max_change'] = 0.0

        batch_features_list.append(feat)

    features = pd.DataFrame(batch_features_list)

    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id', how='left')
    ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=['control_type'])

    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')

    features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Reorder: enriched ratio features first, then alphabetical rest, truncate to 80
    enriched_prefixes = [
        'heat_flow_net', 'temp_stability', 'our_per_aeration', 'our_per_do',
        'feed_base_ratio', 'sugar_per_do', 'aa_mass_bal', 'base_acid_ratio',
        'rpm_per_do', 'do_consumption_rate', 'raman_slope', 'raman_curvature',
        'raman_energy', 'raman_pc1_pc2_ratio',
        'aa_r_snv_slope', 'aa_r_snv_curve', 'aa_r_snv_energy',
    ]

    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    enriched_cols = []
    for prefix in enriched_prefixes:
        enriched_cols.extend([c for c in feature_cols if c.startswith(prefix) and c not in enriched_cols])

    other_cols = [c for c in feature_cols if c not in enriched_cols]
    ordered = ['sample_id', 'batch_id'] + enriched_cols + other_cols
    features = features[ordered]

    # Truncate to 80 features
    final_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    if len(final_cols) > 80:
        keep = ['sample_id', 'batch_id'] + final_cols[:80]
        features = features[keep]

    return features
