"""Creative 02: Heat-centric physics features.

Generated.heat is the #1 feature. This strategy goes deep on heat dynamics:
- Heat rate (dQ/dt)
- Specific heat (Q/Volume)
- Heat per biomass proxy (Q/CER)
- Heat acceleration (2nd derivative)
- Heat-to-agitation ratio (Q/RPM)

Only keeps minimal other features to avoid dilution.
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
MAX_RAMAN = 6

# Key heat and metabolic columns to keep full stats for
CORE_VARS = ['Generated.heat', 'Carbon.evolution', 'Oxygen.Uptake',
             'Dissolved.oxygen', 'Agitator.RPM', 'Temperature']
# Other vars: mean only
OTHER_VARS = ['Substrate.concentration', 'pH', 'Vessel.Volume', 'Vessel.Weight',
              'Ammonia.shots', 'Acid.flow', 'Base.flow', 'Sugar.feed']


def _find_col(cols, keyword):
    for c in cols:
        if keyword in c:
            return c
    return None


def _compute_heat_physics(df, time_col):
    """Compute physics features within each sample_id window."""
    results = {}
    heat_col = _find_col(df.columns, 'Generated.heat')
    cer_col = _find_col(df.columns, 'Carbon.evolution')
    our_col = _find_col(df.columns, 'Oxygen.Uptake')
    vol_col = _find_col(df.columns, 'Vessel.Volume')
    rpm_col = _find_col(df.columns, 'Agitator.RPM')
    do2_col = _find_col(df.columns, 'Dissolved.oxygen')

    def slope(x, y):
        x, y = x.values, y.values
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() < 3:
            return 0.0
        x_m, y_m = x[mask] - x[mask].mean(), y[mask] - y[mask].mean()
        return (x_m * y_m).sum() / ((x_m**2).sum() + 1e-8)

    grouped = df.groupby('sample_id')

    physics = pd.DataFrame(index=grouped.groups.keys())
    physics.index.name = 'sample_id'

    if heat_col:
        physics['heat_slope'] = grouped.apply(lambda g: slope(g[time_col], g[heat_col]), include_groups=False).values
        physics['heat_early_late_ratio'] = grouped.apply(
            lambda g: g[heat_col].iloc[-1] / (g[heat_col].iloc[0] + 1e-8)
            if len(g) > 3 else 1.0, include_groups=False
        ).values
        physics['heat_stability'] = grouped.apply(
            lambda g: g[heat_col].diff().std() / (g[heat_col].mean() + 1e-8),
            include_groups=False
        ).values

    if heat_col and cer_col:
        physics['heat_per_cer'] = grouped.apply(
            lambda g: g[heat_col].mean() / (g[cer_col].mean() + 1e-8), include_groups=False
        ).values
    if heat_col and our_col:
        physics['heat_per_our'] = grouped.apply(
            lambda g: g[heat_col].mean() / (g[our_col].mean() + 1e-8), include_groups=False
        ).values
    if heat_col and vol_col:
        physics['specific_heat'] = grouped.apply(
            lambda g: g[heat_col].mean() / (g[vol_col].mean() + 1e-8), include_groups=False
        ).values
    if heat_col and rpm_col:
        physics['heat_per_rpm'] = grouped.apply(
            lambda g: g[heat_col].mean() / (g[rpm_col].mean() + 1e-8), include_groups=False
        ).values
    if our_col and cer_col:
        physics['our_cer_ratio'] = grouped.apply(
            lambda g: g[our_col].mean() / (g[cer_col].mean() + 1e-8), include_groups=False
        ).values

    return physics.reset_index()


def extract_features(df):
    df = df.copy()
    raman_all = [c for c in df.columns if c.startswith('spc_')]
    raman = sorted(raman_all, key=lambda x: int(x.split('_')[1]))[:MAX_RAMAN]
    process = [c for c in df.columns
               if c not in SKIP and c not in LEAKAGE
               and c not in REFERENCE and c not in raman_all]

    for c in process + raman:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    time_col = _find_col(df.columns, 'Time..h.')
    if time_col is None:
        time_col = 'step_idx'

    # Aggregation: full stats for core, mean only for others
    agg = {}
    for c in process:
        is_core = any(kw in c for kw in CORE_VARS)
        agg[c] = ['mean', 'std', 'last'] if is_core else ['mean']
    for c in raman:
        agg[c] = ['mean', 'std']

    grouped = df.groupby('sample_id').agg(agg)
    grouped.columns = [f"{c}__{s}" for c, s in grouped.columns]

    # Physics features
    physics = _compute_heat_physics(df, time_col)

    if 'sample_id' not in physics.columns:
        physics['sample_id'] = physics.index.astype(str) if hasattr(physics.index, 'astype') else physics.index

    # Metadata
    meta = df.groupby('sample_id').agg(
        batch_id=('batch_id', 'first'),
        control_type=('control_type', 'first'),
        window_pct=('window_pct', 'first'),
        window_length=('step_idx', 'count'),
    ).reset_index()
    ctrl_dum = pd.get_dummies(meta['control_type'], prefix='ctrl', dtype='float64')
    meta = pd.concat([meta, ctrl_dum], axis=1)

    # Merge
    features = meta.merge(grouped.reset_index(), on='sample_id', how='inner')
    features = features.merge(physics, on='sample_id', how='inner')

    num_cols = features.select_dtypes(include=np.number).columns
    feat_cols = [c for c in num_cols if c not in ('sample_id', 'batch_id')]
    features[feat_cols] = (features[feat_cols]
                           .fillna(0).replace([np.inf, -np.inf], 0).clip(-1e6, 1e6))

    return features
