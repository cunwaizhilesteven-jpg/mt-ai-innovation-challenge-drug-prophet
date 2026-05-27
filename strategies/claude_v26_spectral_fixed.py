# Name: v26_spectral_fixed
# Hypothesis: Minimal fix of spectral_metabolic_physics — only change the two wrong column names.
# If this beats 4.1212, the physics features are useful. If it's worse, the bugs were beneficial.
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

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
                if len(vals) > 0:
                    feat[f'{col}__mean'] = np.mean(vals)
                else:
                    feat[f'{col}__mean'] = 0.0

        raman_vals = []
        for col in raman_cols:
            if col in group.columns:
                vals = group[col].values
                vals = vals[~np.isnan(vals) & ~np.isinf(vals)]
                if len(vals) > 0:
                    mv = np.mean(vals)
                    feat[f'{col}__mean'] = mv
                    raman_vals.append(mv)
                else:
                    raman_vals.append(0.0)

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

        # FIXED: correct column names
        if 'Heating.water.flow.rate.Fh.L.h.' in group.columns:
            Fh = group['Heating.water.flow.rate.Fh.L.h.'].values
            Fh = Fh[~np.isnan(Fh) & ~np.isinf(Fh)]
        else:
            Fh = np.array([])

        if 'Heating.cooling.water.flow.rate.Fc.L.h.' in group.columns:  # FIXED
            Fc = group['Heating.cooling.water.flow.rate.Fc.L.h.'].values
            Fc = Fc[~np.isnan(Fc) & ~np.isinf(Fc)]
        else:
            Fc = np.array([])

        if 'Temperature.T.K.' in group.columns:  # FIXED
            T = group['Temperature.T.K.'].values
            T = T[~np.isnan(T) & ~np.isinf(T)]
        else:
            T = np.array([])

        if len(Fh) > 0 and len(Fc) > 0:
            min_len = min(len(Fh), len(Fc))
            if min_len > 0:
                feat['heat_flow_net'] = np.mean(Fh[:min_len] - Fc[:min_len])
            else:
                feat['heat_flow_net'] = 0.0
        else:
            feat['heat_flow_net'] = 0.0

        if len(T) > 0 and np.mean(T) != 0:
            feat['temp_stability'] = np.std(T) / abs(np.mean(T))
        else:
            feat['temp_stability'] = 0.0

        if 'Base.flow.rate.Fb.L.h.' in group.columns:
            Fb = group['Base.flow.rate.Fb.L.h.'].values
            Fb = Fb[~np.isnan(Fb) & ~np.isinf(Fb)]
        else:
            Fb = np.array([])

        if 'Acid.flow.rate.Fa.L.h.' in group.columns:
            Fa = group['Acid.flow.rate.Fa.L.h.'].values
            Fa = Fa[~np.isnan(Fa) & ~np.isinf(Fa)]
        else:
            Fa = np.array([])

        if 'Dissolved.oxygen.concentration.DO2.mg.L.' in group.columns:
            DO = group['Dissolved.oxygen.concentration.DO2.mg.L.'].values
            DO = DO[~np.isnan(DO) & ~np.isinf(DO)]
        else:
            DO = np.array([])

        if len(Fb) > 0 and len(Fa) > 0:
            mean_b = np.mean(Fb) if len(Fb) > 0 else 0
            mean_a = np.mean(Fa) if len(Fa) > 0 else 1e-6
            feat['base_acid_ratio'] = mean_b / (abs(mean_a) + 1e-8)
        else:
            feat['base_acid_ratio'] = 0.0

        if len(DO) > 0 and len(t) > 1:
            if np.std(t) > 0:
                do_slope = np.polyfit(t[:len(DO)], DO, 1)[0]
                feat['do_consumption_rate'] = abs(do_slope)
            else:
                feat['do_consumption_rate'] = 0.0
        else:
            feat['do_consumption_rate'] = 0.0

        if 'Agitator.RPM.RPM.RPM.' in group.columns:
            rpm = group['Agitator.RPM.RPM.RPM.'].values
            rpm = rpm[~np.isnan(rpm) & ~np.isinf(rpm)]
        else:
            rpm = np.array([])

        if len(rpm) > 0 and len(DO) > 0:
            min_len = min(len(rpm), len(DO))
            if min_len > 0:
                feat['rpm_per_do'] = np.mean(rpm[:min_len]) / (np.mean(DO[:min_len]) + 1e-6)
            else:
                feat['rpm_per_do'] = 0.0
        else:
            feat['rpm_per_do'] = 0.0

        if 'Sugar.feed.rate.Fs.L.h.' in group.columns:
            Fs = group['Sugar.feed.rate.Fs.L.h.'].values
            Fs = Fs[~np.isnan(Fs) & ~np.isinf(Fs)]
        else:
            Fs = np.array([])

        if len(Fs) > 0 and len(Fb) > 0:
            min_len = min(len(Fs), len(Fb))
            if min_len > 0:
                feat['feed_base_ratio'] = np.mean(Fs[:min_len]) / (np.mean(Fb[:min_len]) + 1e-6)
            else:
                feat['feed_base_ratio'] = 0.0
        else:
            feat['feed_base_ratio'] = 0.0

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
                        if not np.isnan(val) and not np.isinf(val):
                            feat[f'{col}_w{w}'] = val
                        else:
                            feat[f'{col}_w{w}'] = 0.0
                    else:
                        feat[f'{col}_w{w}'] = 0.0

                vals = []
                for w in [5, 10, 20, 35]:
                    w_data = batch_data[batch_data['window_pct'] == w]
                    if len(w_data) > 0:
                        vals.append(w_data[col].values[0])
                    else:
                        vals.append(0.0)

                vals = np.array(vals)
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

    cols = ['sample_id', 'batch_id'] + [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    features = features[cols]
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Same alphabetical truncation as original
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    if len(feature_cols) > 80:
        keep_cols = ['sample_id', 'batch_id'] + feature_cols[:80]
        features = features[keep_cols]

    return features
