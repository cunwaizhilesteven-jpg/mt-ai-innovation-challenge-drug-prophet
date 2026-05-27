"""Creative 05: Exclude sparse offline variables.

PAA_offline, NH3_offline, Viscosity_offline, Offline_Biomass are measured
infrequently (sparse in early windows). Their mean/std aggregations are
noisy estimates that may hurt more than help.
"""
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id',
        'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.',
    'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
    'X1..No.Raman.spec', 'X1.Raman.spec.recorded',
    'X2.PAT.control.PAT_ref.PAT.ref.',
    'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']
MAX_RAMAN = 10

# Sparse offline vars to EXCLUDE (only measured occasionally)
SPARSE_KEYWORDS = ['offline', 'Offline', 'PAA_offline', 'NH3_offline', 'Viscosity_offline']


def extract_features(df):
    df = df.copy()
    raman_all = [c for c in df.columns if c.startswith('spc_')]
    raman = sorted(raman_all, key=lambda x: int(x.split('_')[1]))[:MAX_RAMAN]

    process_all = [c for c in df.columns
                   if c not in SKIP and c not in LEAKAGE
                   and c not in REFERENCE and c not in raman_all]

    # Filter out sparse offline measurements
    process = [c for c in process_all
               if not any(kw in c for kw in SPARSE_KEYWORDS)]

    for c in process_all + raman:  # coerce all
        df[c] = pd.to_numeric(df[c], errors='coerce')

    agg = {}
    for c in process:
        agg[c] = ['mean', 'std']
    for c in raman:
        agg[c] = ['mean']

    grouped = df.groupby('sample_id').agg(agg)
    grouped.columns = [f"{c}__{s}" for c, s in grouped.columns]

    # Add missingness indicators for sparse vars (signal that they WERE measured)
    missing_features = pd.DataFrame(index=grouped.reset_index()['sample_id'])
    for kw in SPARSE_KEYWORDS:
        sparse_cols = [c for c in process_all if kw in c]
        for sc in sparse_cols[:3]:
            missing_features[f'{sc}_is_measured'] = (
                df.groupby('sample_id')[sc].apply(lambda x: x.notna().mean())
            ).values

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
    features = features.merge(missing_features, on='sample_id', how='inner')

    num_cols = features.select_dtypes(include=np.number).columns
    feat_cols = [c for c in num_cols if c not in ('sample_id', 'batch_id')]
    features[feat_cols] = (features[feat_cols]
                           .fillna(0).replace([np.inf, -np.inf], 0).clip(-1e6, 1e6))

    return features
