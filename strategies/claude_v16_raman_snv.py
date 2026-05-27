# Name: v16_raman_snv
# Hypothesis: Standard Normal Variate (SNV) cleaning on Raman 64 PCs removes
# scatter/baseline noise before computing slope/curvature/energy.
# SNV = (x - mean(x)) / std(x) — standard preprocessing in NIR/Raman spectroscopy.
# Cleaner spectral shape features should better reflect biomass composition changes.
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

    window_features = []
    for (batch, window), group in grouped:
        feat = {'batch_id': batch, 'window_pct': window}
        t = group['t_rel'].values if 't_rel' in group.columns else np.arange(len(group))

        # --- Champion: process means ---
        for col in process_cols:
            if col in group.columns:
                v = robust(group[col].values)
                feat[f'{col}__mean'] = np.mean(v) if len(v) > 0 else 0.0

        # ====== NEW: Raman features with SNV cleaning ======
        raman_vals = []
        for col in raman_cols:
            if col in group.columns:
                v = robust(group[col].values)
                raman_vals.append(np.mean(v) if len(v) > 0 else 0.0)

        if len(raman_vals) > 0:
            raman_arr = np.array(raman_vals)

            # SNV = (x - mean(x)) / std(x) for the 64-PC vector
            raman_snv = (raman_arr - np.mean(raman_arr)) / (np.std(raman_arr) + 1e-8)

            x = np.arange(len(raman_arr))

            # aa_ prefix ensures these survive positional truncation
            if np.std(x) > 0:
                feat['aa_r_snv_slope'] = np.polyfit(x, raman_snv, 1)[0]
            else:
                feat['aa_r_snv_slope'] = 0.0

            if len(raman_snv) >= 3:
                feat['aa_r_snv_curve'] = raman_snv[2] - 2 * raman_snv[1] + raman_snv[0]
            else:
                feat['aa_r_snv_curve'] = 0.0

            feat['aa_r_snv_energy'] = np.sum(raman_snv ** 2)

        # --- Champion: physics ---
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

        if has_DO and len(t) > 1:
            do_v = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            if len(do_v) > 1 and np.std(t[:len(do_v)]) > 0:
                feat['do_consumption_rate'] = abs(np.polyfit(t[:len(do_v)], do_v, 1)[0])
            else:
                feat['do_consumption_rate'] = 0.0
        else:
            feat['do_consumption_rate'] = 0.0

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

    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id', how='left')
    ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=['control_type'])

    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')

    cols = ['sample_id', 'batch_id'] + [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    features = features[cols]

    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(0.0)

    # Reorder: aa_r_ Raman SNV features first to survive truncation
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    aa_cols = [c for c in feature_cols if c.startswith('aa_r_')]
    ctrl_cols = [c for c in feature_cols if c.startswith('ctrl_')]
    other_cols = [c for c in feature_cols if not c.startswith('aa_r_') and not c.startswith('ctrl_')]
    cols = ['sample_id', 'batch_id'] + aa_cols + ctrl_cols + other_cols
    features = features[cols]

    # Truncate to 80
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    if len(feature_cols) > 80:
        keep_cols = ['sample_id', 'batch_id'] + feature_cols[:80]
        features = features[keep_cols]

    return features
