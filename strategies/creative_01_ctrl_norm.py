"""Creative 01: Per-control-type normalization.

Hypothesis: recipe/operator/apc batches have fundamentally different process
dynamics. Normalizing features within each control_type group removes batch-type
bias, letting the model focus on deviations from the type-expected behavior.

This is different from target encoding -- it normalizes the INPUT features, not
the target.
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
MAX_RAMAN = 4
NORM_COLS_LIMIT = 10


def extract_features(df):
    df = df.copy()
    raman_all = [c for c in df.columns if c.startswith('spc_')]
    raman = sorted(raman_all, key=lambda x: int(x.split('_')[1]))[:MAX_RAMAN]
    process = [c for c in df.columns
               if c not in SKIP and c not in LEAKAGE
               and c not in REFERENCE and c not in raman_all]

    for c in process + raman:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    # Standard aggregations
    agg = {}
    for c in process:
        agg[c] = ['mean']  # mean only + normalization = enough signal
    for c in raman:
        agg[c] = ['mean']  # Raman mean only to save features

    grouped = df.groupby('sample_id').agg(agg)
    grouped.columns = [f"{c}__{s}" for c, s in grouped.columns]

    # Per-control_type normalization
    # Compute mean/std of each feature WITHIN each control_type, then z-score
    meta_raw = df.groupby('sample_id').agg(
        batch_id=('batch_id', 'first'),
        control_type=('control_type', 'first'),
        window_pct=('window_pct', 'first'),
    ).reset_index()

    merged = meta_raw.merge(grouped.reset_index(), on='sample_id')

    # Z-score normalize within each control_type (top features only)
    feat_cols = [c for c in grouped.columns if c not in ('sample_id',)]
    norm_cols = feat_cols[:NORM_COLS_LIMIT]
    for ctrl in merged['control_type'].unique():
        mask = merged['control_type'] == ctrl
        for c in norm_cols:
            vals = merged.loc[mask, c]
            mean_v = vals.mean()
            std_v = vals.std() + 1e-8
            merged.loc[mask, f'{c}_ctrl_norm'] = (vals - mean_v) / std_v

    # Metadata
    ctrl_dum = pd.get_dummies(merged['control_type'], prefix='ctrl', dtype='float64')
    meta = pd.concat([
        merged[['sample_id', 'batch_id', 'window_pct']].reset_index(drop=True),
        ctrl_dum.reset_index(drop=True)
    ], axis=1)

    # Drop control_type from merged before merge to avoid duplication
    merged_clean = merged.drop(columns=['control_type'], errors='ignore')
    # Also drop any columns from merged that are already in meta (except sample_id)
    overlap = [c for c in merged_clean.columns if c in meta.columns and c != 'sample_id']
    merged_clean = merged_clean.drop(columns=overlap, errors='ignore')

    features = meta.merge(merged_clean, on='sample_id', how='inner')
    num_cols = features.select_dtypes(include=np.number).columns
    feat_cols = [c for c in num_cols if c not in ('sample_id', 'batch_id')]
    features[feat_cols] = (features[feat_cols]
                           .fillna(0).replace([np.inf, -np.inf], 0).clip(-1e6, 1e6))

    return features
