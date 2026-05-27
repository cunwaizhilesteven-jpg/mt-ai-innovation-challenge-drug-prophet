"""Baseline 02 — Standard (~56 features).

Process variables: mean + std (26 cols × 2 = 52)
Raman: first 10 PCs mean (10 cols)
Metadata: control_type one-hot (3) + window_pct (1)
Extra: window_length (1)
Total: ~67 → adjust Raman to keep under 80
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

MAX_RAMAN = 10


def extract_features(df):
    df = df.copy()

    raman_all = [c for c in df.columns if c.startswith('spc_')]
    raman_cols = sorted(raman_all, key=lambda x: int(x.split('_')[1]))[:MAX_RAMAN]

    process_cols = [c for c in df.columns
                    if c not in SKIP and c not in LEAKAGE
                    and c not in REFERENCE and c not in raman_all]

    for c in process_cols + raman_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    agg = {}
    for c in process_cols:
        agg[c] = ['mean', 'std']
    for c in raman_cols:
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
