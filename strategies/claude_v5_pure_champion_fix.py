# Name: v5_pure_champion_fix
# Hypothesis: Champion's success comes from broad process coverage + window dynamics.
# Minimal change: exclude zero-importance Time/Water to let Substrate/DO2 features in.
# No new features — just better allocation of the 80-feature budget.
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel',
        'Time..h.', 'Water.for.injection.dilution.Fw.L.h.']  # zero-importance in champion
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
             'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.',
             'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']


def extract_features(df):
    process_cols = [c for c in df.columns if c not in SKIP + LEAKAGE + REFERENCE and not c.startswith('spc_')]
    process_cols = [c for c in process_cols if c not in LEAKAGE and c not in REFERENCE]
    raman_cols = [c for c in df.columns if c.startswith('spc_')]

    grouped = df.groupby(['batch_id', 'window_pct'])

    window_features = []
    for (batch, window), group in grouped:
        feat = {'batch_id': batch, 'window_pct': window}
        t = group['t_rel'].values if 't_rel' in group.columns else np.arange(len(group))

        # Process variable means (ALL process cols, same as champion)
        for col in process_cols:
            if col in group.columns:
                vals = group[col].values.astype(float)
                vals = vals[~np.isnan(vals) & ~np.isinf(vals)]
                feat[f'{col}__mean'] = np.mean(vals) if len(vals) > 0 else 0.0

        # Raman spectral features (same as champion)
        raman_vals = []
        for col in raman_cols:
            if col in group.columns:
                vals = group[col].values.astype(float)
                vals = vals[~np.isnan(vals) & ~np.isinf(vals)]
                raman_vals.append(np.mean(vals) if len(vals) > 0 else 0.0)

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
                feat['raman_curvature'] = raman_arr[2] - 2 * raman_arr[1] + raman_arr[0]
            else:
                feat['raman_curvature'] = 0.0
            feat['raman_energy'] = np.sum(raman_arr ** 2)

        # Physics features (same as champion but fixed column names)
        has_Fh = 'Heating.water.flow.rate.Fh.L.h.' in group.columns
        has_Fc = 'Heating.cooling.water.flow.rate.Fc.L.h.' in group.columns
        has_DO = 'Dissolved.oxygen.concentration.DO2.mg.L.' in group.columns
        has_T = 'Temperature.T.K.' in group.columns
        has_Fb = 'Base.flow.rate.Fb.L.h.' in group.columns
        has_Fa = 'Acid.flow.rate.Fa.L.h.' in group.columns
        has_Fs = 'Sugar.feed.rate.Fs.L.h.' in group.columns
        has_RPM = 'Agitator.RPM.RPM.RPM.' in group.columns

        if has_Fh and has_Fc:
            fh = group['Heating.water.flow.rate.Fh.L.h.'].values.astype(float)
            fc = group['Heating.cooling.water.flow.rate.Fc.L.h.'].values.astype(float)
            fh = fh[~np.isnan(fh) & ~np.isinf(fh)]
            fc = fc[~np.isnan(fc) & ~np.isinf(fc)]
            ml = min(len(fh), len(fc))
            feat['heat_flow_net'] = np.mean(fh[:ml] - fc[:ml]) if ml > 0 else 0.0
        else:
            feat['heat_flow_net'] = 0.0

        if has_T:
            temp = group['Temperature.T.K.'].values.astype(float)
            temp = temp[~np.isnan(temp) & ~np.isinf(temp)]
            feat['temp_stability'] = np.std(temp) / (abs(np.mean(temp)) + 1e-8) if len(temp) > 1 else 0.0
        else:
            feat['temp_stability'] = 0.0

        if has_Fb and has_Fa:
            fb = group['Base.flow.rate.Fb.L.h.'].values.astype(float)
            fa = group['Acid.flow.rate.Fa.L.h.'].values.astype(float)
            fb = fb[~np.isnan(fb) & ~np.isinf(fb)]
            fa = fa[~np.isnan(fa) & ~np.isinf(fa)]
            mb = np.mean(fb) if len(fb) > 0 else 0
            ma = np.mean(fa) if len(fa) > 0 else 0
            feat['base_acid_ratio'] = mb / (abs(ma) + 1e-8)
        else:
            feat['base_acid_ratio'] = 0.0

        if has_DO and len(t) > 1:
            do_v = group['Dissolved.oxygen.concentration.DO2.mg.L.'].values.astype(float)
            do_v = do_v[~np.isnan(do_v) & ~np.isinf(do_v)]
            if len(do_v) > 1 and np.std(t[:len(do_v)]) > 0:
                feat['do_consumption_rate'] = abs(np.polyfit(t[:len(do_v)], do_v, 1)[0])
            else:
                feat['do_consumption_rate'] = 0.0
        else:
            feat['do_consumption_rate'] = 0.0

        if has_RPM and has_DO:
            rpm = group['Agitator.RPM.RPM.RPM.'].values.astype(float)
            do_v = group['Dissolved.oxygen.concentration.DO2.mg.L.'].values.astype(float)
            rpm = rpm[~np.isnan(rpm) & ~np.isinf(rpm)]
            do_v = do_v[~np.isnan(do_v) & ~np.isinf(do_v)]
            ml = min(len(rpm), len(do_v))
            feat['rpm_per_do'] = np.mean(rpm[:ml]) / (np.mean(do_v[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['rpm_per_do'] = 0.0

        if has_Fs and has_Fb:
            fs = group['Sugar.feed.rate.Fs.L.h.'].values.astype(float)
            fb = group['Base.flow.rate.Fb.L.h.'].values.astype(float)
            fs = fs[~np.isnan(fs) & ~np.isinf(fs)]
            fb = fb[~np.isnan(fb) & ~np.isinf(fb)]
            ml = min(len(fs), len(fb))
            feat['feed_base_ratio'] = np.mean(fs[:ml]) / (np.mean(fb[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['feed_base_ratio'] = 0.0

        window_features.append(feat)

    # Pivot to batch-level (identical to champion)
    df_w = pd.DataFrame(window_features)
    base_names = [c for c in df_w.columns if c not in ['batch_id', 'window_pct']]

    results = []
    for batch in df_w['batch_id'].unique():
        bd = df_w[df_w['batch_id'] == batch]
        feat = {'batch_id': batch}

        for col in base_names:
            vals = []
            for w in [5, 10, 20, 35]:
                wd = bd[bd['window_pct'] == w]
                if len(wd) > 0:
                    v = wd[col].values[0]
                    vals.append(v if not (np.isnan(v) or np.isinf(v)) else 0.0)
                else:
                    vals.append(0.0)
            vals_arr = np.array(vals)

            for i, w in enumerate([5, 10, 20, 35]):
                feat[f'{col}_w{w}'] = vals_arr[i]

            if np.std(vals_arr) > 0:
                x = np.array([5, 10, 20, 35])
                if np.std(x) > 0 and np.std(vals_arr) > 0:
                    feat[f'{col}_trend'] = np.polyfit(x, vals_arr, 1)[0]
                else:
                    feat[f'{col}_trend'] = 0.0
                feat[f'{col}_max_change'] = np.max(np.abs(np.diff(vals_arr))) if len(vals_arr) > 1 else 0.0
                feat[f'{col}_early_late_diff'] = vals_arr[-1] - vals_arr[0]
            else:
                feat[f'{col}_trend'] = 0.0
                feat[f'{col}_max_change'] = 0.0
                feat[f'{col}_early_late_diff'] = 0.0

        results.append(feat)

    features = pd.DataFrame(results)

    # Control type (same as champion)
    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id', how='left')
    ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=['control_type'])

    # Sample ID
    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')

    cols = ['sample_id', 'batch_id'] + [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    features = features[cols]

    # Robustness
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(0.0)

    # Truncate to 80 (same as champion)
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    if len(feature_cols) > 80:
        keep_cols = ['sample_id', 'batch_id'] + feature_cols[:80]
        features = features[keep_cols]

    return features
