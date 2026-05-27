# Name: trajectory_dynamics
# Hypothesis: Linear trend across windows misses nonlinear trajectory shapes. Capturing acceleration, deceleration, and shape type (early-peak, monotonic, late-surge) for key process variables will better discriminate batch outcomes within wide-target-range folds.
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

# Top process variables from champion
TOP_VARS = [
    'Heating.water.flow.rate.Fh.L.h.',
    'Aeration.rate.Fg.L.h.',
    'Agitator.RPM.RPM.RPM.',
    'Sugar.feed.rate.Fs.L.h.',
    'Air.head.pressure.pressure.bar.',
    'Base.flow.rate.Fb.L.h.',
    'Dumped.broth.flow.Fremoved.L.h.',
    'Acid.flow.rate.Fa.L.h.',
    'Cooling.water.flow.rate.Fc.L.h.',
    'Carbon.source.feed.flow.rate.Fs.L.h.',
    'Temperature.Temp.C.',
    'Dissolved.oxygen.concentration.DO2.mg.L.',
    'Cer.RQ.CER.RQ.',
    'Our.RQ.OUR.RQ.',
]

def extract_features(df):
    process_cols = [c for c in df.columns if c not in SKIP + LEAKAGE + REFERENCE and not c.startswith('spc_')]
    process_cols = [c for c in process_cols if c not in LEAKAGE and c not in REFERENCE]
    raman_cols = [c for c in df.columns if c.startswith('spc_')]

    # Window-level aggregation
    grouped = df.groupby(['batch_id', 'window_pct'])
    window_features = []
    for (batch, window), group in grouped:
        feat = {'batch_id': batch, 'window_pct': window}

        # All process vars mean + std
        for col in process_cols:
            if col in group.columns:
                vals = group[col].values
                vals = vals[~np.isnan(vals) & ~np.isinf(vals)]
                if len(vals) > 0:
                    feat[f'{col}__mean'] = np.mean(vals)
                    feat[f'{col}__std'] = np.std(vals) if len(vals) > 1 else 0.0
                else:
                    feat[f'{col}__mean'] = 0.0
                    feat[f'{col}__std'] = 0.0

        # Raman spectral features
        raman_vals = []
        for col in raman_cols:
            if col in group.columns:
                vals = group[col].values
                vals = vals[~np.isnan(vals) & ~np.isinf(vals)]
                raman_vals.append(np.mean(vals) if len(vals) > 0 else 0.0)
        if len(raman_vals) > 1:
            x = np.arange(len(raman_vals))
            if np.std(x) > 0 and np.std(raman_vals) > 0:
                feat['raman_slope'] = np.polyfit(x, raman_vals, 1)[0]
            else:
                feat['raman_slope'] = 0.0

        # Physics features
        T = group['Temperature.Temp.C.'].values if 'Temperature.Temp.C.' in group.columns else np.array([])
        T = T[~np.isnan(T) & ~np.isinf(T)]
        feat['temp_stability'] = np.std(T) / (abs(np.mean(T)) + 1e-8) if len(T) > 0 else 0.0

        DO = group['Dissolved.oxygen.concentration.DO2.mg.L.'].values if 'Dissolved.oxygen.concentration.DO2.mg.L.' in group.columns else np.array([])
        DO = DO[~np.isnan(DO) & ~np.isinf(DO)]
        if len(DO) > 1:
            t = group['Time..h.'].values if 'Time..h.' in group.columns else np.arange(len(DO))
            if np.std(t) > 0:
                feat['do_slope'] = np.polyfit(t[:len(DO)], DO, 1)[0]
            else:
                feat['do_slope'] = 0.0
        else:
            feat['do_slope'] = 0.0

        Fb = group['Base.flow.rate.Fb.L.h.'].values if 'Base.flow.rate.Fb.L.h.' in group.columns else np.array([])
        Fa = group['Acid.flow.rate.Fa.L.h.'].values if 'Acid.flow.rate.Fa.L.h.' in group.columns else np.array([])
        Fb = Fb[~np.isnan(Fb) & ~np.isinf(Fb)]
        Fa = Fa[~np.isnan(Fa) & ~np.isinf(Fa)]
        mean_b = np.mean(Fb) if len(Fb) > 0 else 0.0
        mean_a = np.mean(Fa) if len(Fa) > 0 else 1e-6
        feat['base_acid_ratio'] = mean_b / (abs(mean_a) + 1e-8)

        window_features.append(feat)

    df_window = pd.DataFrame(window_features)

    # === Pivot to batch level + trajectory features ===
    batch_features_list = []
    for batch in df_window['batch_id'].unique():
        batch_data = df_window[df_window['batch_id'] == batch]
        feat = {'batch_id': batch}

        # Collect per-window values for trajectory analysis
        traj_data = {}  # col -> [w5, w10, w20, w35]
        for col in df_window.columns:
            if col in ['batch_id', 'window_pct']:
                continue
            vals = []
            for w in [5, 10, 20, 35]:
                w_data = batch_data[batch_data['window_pct'] == w]
                if len(w_data) > 0:
                    v = w_data[col].values[0]
                    v = v if not (np.isnan(v) or np.isinf(v)) else 0.0
                else:
                    v = 0.0
                vals.append(v)
                feat[f'{col}_w{w}'] = v
            traj_data[col] = np.array(vals)

            # Cross-window trend (linear slope)
            if np.std(vals) > 0:
                x = np.array([5, 10, 20, 35])
                feat[f'{col}_trend'] = np.polyfit(x, vals, 1)[0]
                feat[f'{col}_range'] = vals[-1] - vals[0]
                feat[f'{col}_max_change'] = np.max(np.abs(np.diff(vals))) if len(vals) > 1 else 0.0
            else:
                feat[f'{col}_trend'] = 0.0
                feat[f'{col}_range'] = 0.0
                feat[f'{col}_max_change'] = 0.0

        # === NEW: Trajectory shape features for key variables ===
        for var in TOP_VARS:
            mean_key = f'{var}__mean'
            if mean_key not in traj_data:
                continue
            vals = traj_data[mean_key]
            if np.all(vals == 0):
                continue

            # Normalize to [0,1] for shape comparison
            vmin, vmax = np.min(vals), np.max(vals)
            if vmax - vmin > 1e-8:
                vals_norm = (vals - vmin) / (vmax - vmin)
            else:
                vals_norm = np.zeros_like(vals)

            # Acceleration: (w20-w10)/10 - (w10-w5)/5
            early_rate = (vals[1] - vals[0]) / 5.0 if abs(vals[0]) > 1e-6 else 0.0
            mid_rate = (vals[2] - vals[1]) / 10.0
            late_rate = (vals[3] - vals[2]) / 15.0
            feat[f'{var}_acceleration'] = mid_rate - early_rate
            feat[f'{var}_deceleration'] = late_rate - mid_rate

            # Curvature: second derivative estimate
            # Using three points: w10, w20, w35
            d1 = (vals[2] - vals[1]) / 10.0
            d2 = (vals[3] - vals[2]) / 15.0
            feat[f'{var}_curvature'] = (d2 - d1) / 12.5  # average step

            # Shape classification: early peak vs late surge
            # Early peak: max in first 2 windows
            early_max = max(vals[0], vals[1])
            late_max = max(vals[2], vals[3])
            if late_max > 1e-6:
                feat[f'{var}_early_vs_late'] = early_max / late_max
            else:
                feat[f'{var}_early_vs_late'] = 1.0

            # Monotonicity score: how many direction changes
            diffs = np.diff(vals)
            signs = np.sign(diffs)
            key_len = min(len(var), 8)
            if len(signs) >= 2:
                sign_changes = np.sum(np.abs(np.diff(signs))) / 2.0
                feat[f'{var}_sign_changes'] = sign_changes
            else:
                feat[f'{var}_sign_changes'] = 0.0

            # Relative change: (w35 - w5) / mean
            mean_val = np.mean(np.abs(vals)) + 1e-6
            feat[f'{var}_rel_change'] = (vals[-1] - vals[0]) / mean_val

        # === Cross-variable trajectory correlations ===
        top_keys = [f'{v}__mean' for v in TOP_VARS[:8]]
        for i, k1 in enumerate(top_keys[:5]):
            for k2 in top_keys[i+1:i+3]:
                if k1 in traj_data and k2 in traj_data and len(top_keys) > i+1:
                    v1 = traj_data[k1]
                    v2 = traj_data[k2]
                    if np.std(v1) > 1e-8 and np.std(v2) > 1e-8:
                        corr = np.corrcoef(v1, v2)[0, 1]
                        feat[f'{k1}_corr_{k2}'] = corr if not np.isnan(corr) else 0.0
                    else:
                        feat[f'{k1}_corr_{k2}'] = 0.0

        batch_features_list.append(feat)

    features = pd.DataFrame(batch_features_list)

    # Add control type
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

    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(0.0)

    # Limit to 80
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    if len(feature_cols) > 80:
        keep_cols = ['sample_id', 'batch_id'] + feature_cols[:80]
        features = features[keep_cols]

    return features
