"""Creative 03: Raman-focused strategy.

Raman PCs (especially spc_009, spc_011, spc_012) appear consistently in top
features. This strategy uses MORE Raman PCs with richer aggregation, plus
inter-PC ratios to capture spectral shape changes.

Keeps minimal process features to avoid diluting the Raman signal.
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
MAX_RAMAN = 20

TOP_PROCESS = ['Generated.heat', 'Dissolved.oxygen', 'Oxygen.Uptake',
               'Carbon.evolution', 'Agitator.RPM', 'pH']


def _find_col(cols, keyword):
    for c in cols:
        if keyword in c:
            return c
    return None


def extract_features(df):
    df = df.copy()
    raman_all = [c for c in df.columns if c.startswith('spc_')]
    raman = sorted(raman_all, key=lambda x: int(x.split('_')[1]))[:MAX_RAMAN]

    process_all = [c for c in df.columns
                   if c not in SKIP and c not in LEAKAGE
                   and c not in REFERENCE and c not in raman_all]

    # Filter to top process vars only
    process = [c for c in process_all
               if any(kw in c for kw in TOP_PROCESS)]

    for c in process_all + raman:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    # Aggregation: rich Raman, light process
    agg = {}
    for c in process:
        agg[c] = ['mean', 'std']
    for c in raman:
        agg[c] = ['mean', 'std']  # Both moments for Raman

    grouped = df.groupby('sample_id').agg(agg)
    grouped.columns = [f"{c}__{s}" for c, s in grouped.columns]

    # Raman PC ratios: adjacent PC pairs capture spectral shape
    ratio_features = pd.DataFrame(index=grouped.reset_index()['sample_id'])
    for i in range(min(len(raman) - 1, 10)):
        pc_a = f"{raman[i]}__mean"
        pc_b = f"{raman[i+1]}__mean"
        if pc_a in grouped.columns and pc_b in grouped.columns:
            name = f"raman_ratio_{i+1:02d}_{i+2:02d}"
            ratio_features[name] = (grouped[pc_a] / (grouped[pc_b] + 1e-8)).values

    # Raman PC diversity: std of all PC means captures spectral flatness
    pc_means = [f"{r}__mean" for r in raman]
    existing = [c for c in pc_means if c in grouped.columns]
    if existing:
        ratio_features['raman_diversity'] = grouped[existing].std(axis=1).values
        ratio_features['raman_total_intensity'] = grouped[existing].sum(axis=1).values

    grouped = grouped.reset_index()

    metadata = df.groupby('sample_id').agg(
        batch_id=('batch_id', 'first'),
        control_type=('control_type', 'first'),
        window_pct=('window_pct', 'first'),
    ).reset_index()
    ctrl_dum = pd.get_dummies(metadata['control_type'], prefix='ctrl', dtype='float64')
    meta = pd.concat([metadata, ctrl_dum], axis=1)

    features = meta.merge(grouped, on='sample_id', how='inner')
    features = features.merge(ratio_features, on='sample_id', how='inner')

    num_cols = features.select_dtypes(include=np.number).columns
    feat_cols = [c for c in num_cols if c not in ('sample_id', 'batch_id')]
    features[feat_cols] = (features[feat_cols]
                           .fillna(0).replace([np.inf, -np.inf], 0).clip(-1e6, 1e6))

    return features
