# Name: v3_hybrid_ratios
# Hypothesis: Champion's broad process coverage + aa_-prefixed ratio features
# that survive alphabetical truncation, displacing low-value Raman tail features.
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
             'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.',
             'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']


def robust(arr):
    a = arr.astype(float)
    a = a[~np.isnan(a) & ~np.isinf(a)]
    return a


def extract_features(df):
    process_cols = [c for c in df.columns if c not in SKIP + LEAKAGE + REFERENCE and not c.startswith('spc_')]
    process_cols = [c for c in process_cols if c not in LEAKAGE and c not in REFERENCE]
    raman_cols = [c for c in df.columns if c.startswith('spc_')]

    grouped = df.groupby(['batch_id', 'window_pct'])

    # Ratio definitions with aa_ prefix to survive truncation
    ratio_defs = [
        ('Sugar.feed.rate.Fs.L.h.', 'Agitator.RPM.RPM.RPM.', 'aa_feed_per_rpm'),
        ('Aeration.rate.Fg.L.h.', 'Agitator.RPM.RPM.RPM.', 'aa_air_per_rpm'),
        ('Heating.water.flow.rate.Fh.L.h.', 'Heating.cooling.water.flow.rate.Fc.L.h.', 'aa_heat_cool_ratio'),
    ]

    window_features = []
    for (batch, window), group in grouped:
        feat = {'batch_id': batch, 'window_pct': window}
        t = group['t_rel'].values if 't_rel' in group.columns else np.arange(len(group))

        # --- Champion features: process means ---
        for col in process_cols:
            if col in group.columns:
                v = robust(group[col].values)
                feat[f'{col}__mean'] = np.mean(v) if len(v) > 0 else 0.0

        # --- Champion: Raman spectral features ---
        raman_vals = []
        for col in raman_cols:
            if col in group.columns:
                v = robust(group[col].values)
                raman_vals.append(np.mean(v) if len(v) > 0 else 0.0)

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

        # --- Champion: physics features (fixed column names) ---
        has_T = 'Temperature.T.K.' in group.columns
        has_Fh = 'Heating.water.flow.rate.Fh.L.h.' in group.columns
        has_Fc = 'Heating.cooling.water.flow.rate.Fc.L.h.' in group.columns
        has_DO = 'Dissolved.oxygen.concentration.DO2.mg.L.' in group.columns
        has_Fb = 'Base.flow.rate.Fb.L.h.' in group.columns
        has_Fa = 'Acid.flow.rate.Fa.L.h.' in group.columns
        has_Fs = 'Sugar.feed.rate.Fs.L.h.' in group.columns
        has_RPM = 'Agitator.RPM.RPM.RPM.' in group.columns

        # Heat flow net
        if has_Fh and has_Fc:
            fh = robust(group['Heating.water.flow.rate.Fh.L.h.'].values)
            fc = robust(group['Heating.cooling.water.flow.rate.Fc.L.h.'].values)
            min_l = min(len(fh), len(fc))
            feat['heat_flow_net'] = np.mean(fh[:min_l] - fc[:min_l]) if min_l > 0 else 0.0
        else:
            feat['heat_flow_net'] = 0.0

        # Temperature stability
        if has_T:
            temp = robust(group['Temperature.T.K.'].values)
            feat['temp_stability'] = np.std(temp) / (abs(np.mean(temp)) + 1e-8) if len(temp) > 1 else 0.0
        else:
            feat['temp_stability'] = 0.0

        # Base-acid ratio
        if has_Fb and has_Fa:
            fb = robust(group['Base.flow.rate.Fb.L.h.'].values)
            fa = robust(group['Acid.flow.rate.Fa.L.h.'].values)
            mb = np.mean(fb) if len(fb) > 0 else 0
            ma = np.mean(fa) if len(fa) > 0 else 0
            feat['base_acid_ratio'] = mb / (abs(ma) + 1e-8)
        else:
            feat['base_acid_ratio'] = 0.0

        # DO consumption rate
        if has_DO and len(t) > 1:
            do_v = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            if len(do_v) > 1 and np.std(t[:len(do_v)]) > 0:
                feat['do_consumption_rate'] = abs(np.polyfit(t[:len(do_v)], do_v, 1)[0])
            else:
                feat['do_consumption_rate'] = 0.0
        else:
            feat['do_consumption_rate'] = 0.0

        # RPM per DO
        if has_RPM and has_DO:
            rpm = robust(group['Agitator.RPM.RPM.RPM.'].values)
            do_v = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            min_l = min(len(rpm), len(do_v))
            feat['rpm_per_do'] = np.mean(rpm[:min_l]) / (np.mean(do_v[:min_l]) + 1e-6) if min_l > 0 else 0.0
        else:
            feat['rpm_per_do'] = 0.0

        # Feed-base ratio
        if has_Fs and has_Fb:
            fs = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            fb = robust(group['Base.flow.rate.Fb.L.h.'].values)
            min_l = min(len(fs), len(fb))
            feat['feed_base_ratio'] = np.mean(fs[:min_l]) / (np.mean(fb[:min_l]) + 1e-6) if min_l > 0 else 0.0
        else:
            feat['feed_base_ratio'] = 0.0

        # --- NEW: Cross-variable ratios with aa_ prefix ---
        for num_col, den_col, name in ratio_defs:
            if num_col in group.columns and den_col in group.columns:
                n = robust(group[num_col].values)
                d = robust(group[den_col].values)
                feat[name] = np.mean(n) / (abs(np.mean(d)) + 1e-8) if len(n) > 0 and len(d) > 0 else 0.0
            else:
                feat[name] = 0.0

        window_features.append(feat)

    # Pivot to batch-level
    df_w = pd.DataFrame(window_features)

    # Collect all feature base names from df_w (excluding batch_id, window_pct)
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

            # Cross-window dynamics
            if np.std(vals) > 1e-8:
                x = np.array([5, 10, 20, 35])
                feat[f'{col}_trend'] = np.polyfit(x, vals, 1)[0]
                feat[f'{col}_max_change'] = np.max(np.abs(np.diff(vals)))
                feat[f'{col}_early_late_diff'] = vals[-1] - vals[0]
            else:
                feat[f'{col}_trend'] = 0.0
                feat[f'{col}_max_change'] = 0.0
                feat[f'{col}_early_late_diff'] = 0.0

        results.append(feat)

    features = pd.DataFrame(results)

    # Control type
    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id', how='left')
    ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=['control_type'])

    # Sample ID
    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')

    # Robustness
    fc = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    features[fc] = features[fc].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e6, 1e6)

    # Reorder: aa_ ratio features FIRST so they survive positional truncation
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    aa_cols = [c for c in feature_cols if c.startswith('aa_')]
    other_cols = [c for c in feature_cols if not c.startswith('aa_')]
    cols = ['sample_id', 'batch_id'] + aa_cols + other_cols
    features = features[cols]

    # Truncate to 80
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    if len(feature_cols) > 80:
        keep_cols = ['sample_id', 'batch_id'] + feature_cols[:80]
        features = features[keep_cols]

    return features
