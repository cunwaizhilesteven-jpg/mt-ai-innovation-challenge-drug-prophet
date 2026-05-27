"""Baseline 03 — Rich features (~78 features).

Process: mean + std (29 cols × 2 = 58)
Key process last (5 cols)
Raman: first 10 PCs mean (10)
Metadata: control_type one-hot (3) + window_pct (1)
Extra: window_length (1) + 5 key ratios (mean)
Total: 58 + 5 + 10 + 5 + 5 = ~83 → adjust Raman to stay under 80.
"""
KEY_LAST_COLS = [
    'Dissolved.oxygen', 'Oxygen.Uptake.Rate',
    'Carbon.evolution.rate', 'Substrate.concentration', 'Penicillin',
]
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id',
        'window_pct', 'step_idx', 't_rel']

LEAKAGE = [
    'Offline.Penicillin.concentration.P_offline.P.g.L...1...',
    'Penicillin.concentration.P.g.L.',
]

REFERENCE = [
    'Fault.reference.Fault_ref.Fault.ref.',
    'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
    'X1..No.Raman.spec', 'X1.Raman.spec.recorded',
    'X2.PAT.control.PAT_ref.PAT.ref.',
    'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag',
]

MAX_RAMAN = 7

# Key column names (may vary in actual CSV — will match by substring)
RATIO_PAIRS = [
    # (numerator_keyword, denominator_keyword, ratio_name)
    ('Oxygen.Uptake.Rate', 'Carbon.evolution.rate', 'OUR_CER_ratio'),
    ('Dissolved.oxygen', 'Oxygen.Uptake.Rate', 'DO2_OUR_ratio'),
    ('Oxygen.in.percent', 'carbon.dioxide.percent', 'O2_CO2_ratio'),
    ('Sugar.feed', 'Substrate.concentration', 'sugar_substrate_ratio'),
    ('Generated.heat', 'Vessel.Volume', 'heat_volume_ratio'),
]


def _find_col(cols, keyword):
    matches = [c for c in cols if keyword in c]
    return matches[0] if matches else None


def extract_features(df):
    df = df.copy()

    raman_all = [c for c in df.columns if c.startswith('spc_')]
    raman_cols_all = sorted(raman_all, key=lambda x: int(x.split('_')[1]))
    raman_cols = raman_cols_all[:MAX_RAMAN]

    process_cols = [c for c in df.columns
                    if c not in SKIP and c not in LEAKAGE
                    and c not in REFERENCE and c not in raman_all]

    for c in process_cols + raman_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    # --- Ratio columns (before aggregation) ---
    all_cols = list(df.columns)
    ratio_cols = []
    for kw_num, kw_den, name in RATIO_PAIRS:
        col_num = _find_col(all_cols, kw_num)
        col_den = _find_col(all_cols, kw_den)
        if col_num and col_den:
            df[name] = df[col_num] / (df[col_den] + 1e-8)
            ratio_cols.append(name)

    agg = {}
    for c in process_cols:
        is_key = any(kw in c for kw in KEY_LAST_COLS)
        agg[c] = ['mean', 'std', 'last'] if is_key else ['mean', 'std']
    for c in raman_cols:
        agg[c] = ['mean']
    for c in ratio_cols:
        agg[c] = ['mean']

    grouped = df.groupby('sample_id').agg(agg)
    grouped.columns = [f"{c}__{s}" for c, s in grouped.columns]
    grouped = grouped.reset_index()

    meta = df.groupby('sample_id').agg(
        batch_id=('batch_id', 'first'),
        control_type=('control_type', 'first'),
        window_pct=('window_pct', 'first'),
        window_length=('step_idx', 'count'),
    ).reset_index()
    ctrl_dum = pd.get_dummies(meta['control_type'], prefix='ctrl', dtype='float64')
    meta = pd.concat([meta, ctrl_dum], axis=1)

    features = meta.merge(grouped, on='sample_id', how='inner')

    num_cols = features.select_dtypes(include=np.number).columns
    feat_cols = [c for c in num_cols if c not in ('sample_id', 'batch_id')]
    features[feat_cols] = (features[feat_cols]
                           .fillna(0)
                           .replace([np.inf, -np.inf], 0)
                           .clip(-1e6, 1e6))

    return features
