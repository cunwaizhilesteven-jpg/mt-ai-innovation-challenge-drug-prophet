# Name: v6_paper_physics
# Hypothesis: Paper-derived metabolic features (RQ, DO2 stress thresholds, O2 balance)
# encode real biochemical mechanisms better than blind ratio features.
# RQ = CER/OUR is the #1 metabolic indicator (paper Eq. 32).
# DO2 stress uses exact tanh thresholds from paper (30% pen, 10% biomass, Eq. 18-19).
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel',
        'Time..h.', 'Water.for.injection.dilution.Fw.L.h.']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
             'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.',
             'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

DO2_CRIT_P = 30.0  # % air sat — penicillin production impaired below (Vardar & Lilly 1982)
DO2_CRIT_X = 10.0  # % air sat — biomass growth impaired below
A_INHIB = 1.0
DO2_SAT_MG_L = 8.0  # approx mg/L at 100% air sat, 298K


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

        # --- Champion: process means ---
        for col in process_cols:
            if col in group.columns:
                v = robust(group[col].values)
                feat[f'{col}__mean'] = np.mean(v) if len(v) > 0 else 0.0

        # --- Champion: Raman features ---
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
            if len(raman_arr) >= 3:
                feat['raman_curvature'] = raman_arr[2] - 2 * raman_arr[1] + raman_arr[0]
            else:
                feat['raman_curvature'] = 0.0
            feat['raman_energy'] = np.sum(raman_arr ** 2)

        # ====== PAPER-DERIVED FEATURES ======

        has_OUR = 'Oxygen.Uptake.Rate.OUR..g.min...1...' in group.columns
        has_CER = 'Carbon.evolution.rate.CER.g.h.' in group.columns
        has_DO2 = 'Dissolved.oxygen.concentration.DO2.mg.L.' in group.columns

        # 1. RQ = CER/OUR — the #1 metabolic indicator (paper Eq. 32)
        if has_OUR and has_CER:
            our = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            cer = robust(group['Carbon.evolution.rate.CER.g.h.'].values)
            m_our = np.mean(our) if len(our) > 0 else 0.0
            m_cer = np.mean(cer) if len(cer) > 0 else 0.0
            # OUR in g/min = g/min, CER in g/h → RQ dimensionless
            feat['aa_rq'] = (m_cer / 60.0) / (m_our + 1e-8)
        else:
            feat['aa_rq'] = 0.0

        # 2. DO2 stress — penicillin production (paper Eq. 18)
        # μP ≈ 0.5 * (1 - tanh(A_inhib * (DO2critP - DO2%)))
        if has_DO2:
            do2 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            m_do2 = np.mean(do2) if len(do2) > 0 else DO2_SAT_MG_L
            do2_pct = m_do2 / DO2_SAT_MG_L * 100.0
            feat['aa_do2_stress'] = 0.5 * (1.0 - np.tanh(A_INHIB * (DO2_CRIT_P - do2_pct)))
        else:
            feat['aa_do2_stress'] = 0.0

        # 3. Oxygen supply/demand balance: DO2 / OUR
        if has_DO2 and has_OUR:
            do2 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            our = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            m_do2 = np.mean(do2) if len(do2) > 0 else 0.0
            m_our = np.mean(our) if len(our) > 0 else 0.0
            feat['aa_o2_balance'] = m_do2 / (m_our + 1e-8)
        else:
            feat['aa_o2_balance'] = 0.0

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

    # Reorder: aa_ features + ctrl FIRST to survive truncation
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    aa_cols = [c for c in feature_cols if c.startswith('aa_')]
    ctrl_cols = [c for c in feature_cols if c.startswith('ctrl_')]
    other_cols = [c for c in feature_cols if not c.startswith('aa_') and not c.startswith('ctrl_')]
    cols = ['sample_id', 'batch_id'] + aa_cols + ctrl_cols + other_cols
    features = features[cols]

    # Truncate to 80
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    if len(feature_cols) > 80:
        keep_cols = ['sample_id', 'batch_id'] + feature_cols[:80]
        features = features[keep_cols]

    return features
