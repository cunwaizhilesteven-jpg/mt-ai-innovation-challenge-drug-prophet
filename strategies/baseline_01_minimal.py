"""Baseline 01 — Minimal (~41 features).

Process variables: mean only (26 cols)
Raman: first 12 PCs mean (12 cols)
Metadata: control_type one-hot (3) + window_pct (1)
Total: ~42 features
"""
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

MAX_RAMAN = 12


def extract_features(df):
    df = df.copy()

    raman_all = [c for c in df.columns if c.startswith('spc_')]
    raman_cols = sorted(raman_all, key=lambda x: int(x.split('_')[1]))[:MAX_RAMAN]

    process_cols = [c for c in df.columns
                    if c not in SKIP and c not in LEAKAGE
                    and c not in REFERENCE and c not in raman_all]

    # Coerce
    for c in process_cols + raman_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    # Aggregate
    agg = {}
    for c in process_cols:
        agg[c] = ['mean']
    for c in raman_cols:
        agg[c] = ['mean']

    grouped = df.groupby('sample_id').agg(agg)
    grouped.columns = [f"{c}__{s}" for c, s in grouped.columns]
    grouped = grouped.reset_index()

    # Metadata
    meta = df.groupby('sample_id').agg(
        batch_id=('batch_id', 'first'),
        control_type=('control_type', 'first'),
        window_pct=('window_pct', 'first'),
    ).reset_index()
    ctrl_dum = pd.get_dummies(meta['control_type'], prefix='ctrl', dtype='float64')
    meta = pd.concat([meta, ctrl_dum], axis=1)

    # Merge
    features = meta.merge(grouped, on='sample_id', how='inner')

    # Robustness
    num_cols = features.select_dtypes(include=np.number).columns
    feat_cols = [c for c in num_cols if c not in ('sample_id', 'batch_id')]
    features[feat_cols] = (features[feat_cols]
                           .fillna(0)
                           .replace([np.inf, -np.inf], 0)
                           .clip(-1e6, 1e6))

    return features
