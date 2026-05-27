"""Auto-evolved 01 - based on claude_spectral_metabolic_physics."""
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
MAX_RAMAN = 6
KEY_LAST_COLS = ['Dissolved.oxygen', 'Generated.heat']

EXTRA_RATIOS = [
    ('Acid.flow.rate.Fa.L.h.', 'Aeration.rate.Fg.L.h.', 'Acid_Aeration_ratio'),
    ('Acid.flow.rate.Fa.L.h.', 'Agitator.RPM.RPM.RPM.', 'Acid_Agitator_ratio'),
    ('Acid.flow.rate.Fa.L.h.', 'Air.head.pressure.pressure.bar.', 'Acid_Air_ratio'),
    ('Acid.flow.rate.Fa.L.h.', 'Base.flow.rate.Fb.L.h.', 'Acid_Base_ratio'),
    ('Acid.flow.rate.Fa.L.h.', 'Dumped.broth.flow.Fremoved.L.h.', 'Acid_Dumped_ratio'),
]

def _find_col(cols, keyword):
    for c in cols:
        if keyword in c:
            return c
    return None

def extract_features(df):
    df = df.copy()
    raman_all = [c for c in df.columns if c.startswith('spc_')]
    raman_cols = sorted(raman_all, key=lambda x: int(x.split('_')[1]))[:MAX_RAMAN]
    process_cols = [c for c in df.columns
                    if c not in SKIP and c not in LEAKAGE
                    and c not in REFERENCE and c not in raman_all]
    for c in process_cols + raman_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    all_cols = list(df.columns)
    ratio_cols = []
    for kw_num, kw_den, name in EXTRA_RATIOS:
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
        agg[c] = ['mean', 'std']
    grouped = df.groupby('sample_id').agg(agg)
    grouped.columns = [f"{c}__{s}" for c, s in grouped.columns]
    grouped = grouped.reset_index()
    meta = df.groupby('sample_id').agg(
        batch_id=('batch_id', 'first'), control_type=('control_type', 'first'),
        window_pct=('window_pct', 'first'), window_length=('step_idx', 'count'),
    ).reset_index()
    ctrl_dum = pd.get_dummies(meta['control_type'], prefix='ctrl', dtype='float64')
    meta = pd.concat([meta, ctrl_dum], axis=1)
    features = meta.merge(grouped, on='sample_id', how='inner')
    num_cols = features.select_dtypes(include=np.number).columns
    feat_cols = [c for c in num_cols if c not in ('sample_id', 'batch_id')]
    features[feat_cols] = (features[feat_cols]
                           .fillna(0).replace([np.inf, -np.inf], 0).clip(-1e6, 1e6))
    return features
