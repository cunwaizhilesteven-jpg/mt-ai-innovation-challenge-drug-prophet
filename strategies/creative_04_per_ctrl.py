"""Creative 04: Per-control-type interaction features.

The target distribution reveals APC batches are fundamentally different:
  recipe:  mean=24.8, std=6.98
  operator: mean=25.1, std=7.43
  apc:     mean=28.2, std=3.16  ← higher + more controlled

This strategy adds ctrl_type × top_feature interactions, letting the model
learn per-control-type slopes for each important feature.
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

# Top features to create per-ctrl interactions for
INTERACT_VARS = [
    'Generated.heat', 'Dissolved.oxygen', 'Oxygen.Uptake',
    'Carbon.evolution', 'Agitator.RPM',
]


def _find_col(cols, keyword):
    for c in cols:
        if keyword in c:
            return c
    return None


def extract_features(df):
    df = df.copy()
    raman_all = [c for c in df.columns if c.startswith('spc_')]
    raman = sorted(raman_all, key=lambda x: int(x.split('_')[1]))[:MAX_RAMAN]
    process = [c for c in df.columns
               if c not in SKIP and c not in LEAKAGE
               and c not in REFERENCE and c not in raman_all]

    for c in process + raman:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    # Standard aggregations: mean+std for top vars, mean only for others
    agg = {}
    for c in process:
        is_top = any(kw in c for kw in INTERACT_VARS)
        agg[c] = ['mean', 'std'] if is_top else ['mean']
    for c in raman:
        agg[c] = ['mean']

    grouped = df.groupby('sample_id').agg(agg)
    grouped.columns = [f"{c}__{s}" for c, s in grouped.columns]

    # Metadata + one-hot
    meta = df.groupby('sample_id').agg(
        batch_id=('batch_id', 'first'),
        control_type=('control_type', 'first'),
        window_pct=('window_pct', 'first'),
        window_length=('step_idx', 'count'),
    ).reset_index()
    ctrl_dum = pd.get_dummies(meta['control_type'], prefix='ctrl', dtype='float64')
    meta = pd.concat([meta, ctrl_dum], axis=1)

    features = meta.merge(grouped.reset_index(), on='sample_id', how='inner')

    # Per-control-type interactions on top features
    ctrl_types = ['ctrl_recipe', 'ctrl_operator', 'ctrl_apc']
    for ctrl in ctrl_types:
        if ctrl not in features.columns:
            continue
        # Find top feature columns (those that match INTERACT_VARS)
        feat_cols = [c for c in grouped.columns
                     if any(kw in c.split('__')[0] for kw in INTERACT_VARS)]
        for fc in feat_cols:
            if fc in features.columns:
                features[f'{fc}__x__{ctrl}'] = features[fc] * features[ctrl]

    num_cols = features.select_dtypes(include=np.number).columns
    feat_cols = [c for c in num_cols if c not in ('sample_id', 'batch_id')]
    features[feat_cols] = (features[feat_cols]
                           .fillna(0).replace([np.inf, -np.inf], 0).clip(-1e6, 1e6))

    return features
