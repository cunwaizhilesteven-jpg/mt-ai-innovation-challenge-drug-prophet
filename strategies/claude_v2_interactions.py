# Name: v2_interactions
# Hypothesis: Within-window std (process stability) and cross-variable ratios
# (control balance) capture signal that Raman spectral features miss.
# 77 features: 40 means + 10 dynamics + 12 std + 12 ratios + 3 ctrl
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
             'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.',
             'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

# 10 vars for window means
MEAN_VARS = [
    'Heating.water.flow.rate.Fh.L.h.',
    'Aeration.rate.Fg.L.h.',
    'Agitator.RPM.RPM.RPM.',
    'Sugar.feed.rate.Fs.L.h.',
    'Base.flow.rate.Fb.L.h.',
    'Air.head.pressure.pressure.bar.',
    'Acid.flow.rate.Fa.L.h.',
    'Dumped.broth.flow.Fremoved.L.h.',
    'Heating.cooling.water.flow.rate.Fc.L.h.',
    'Dissolved.oxygen.concentration.DO2.mg.L.',
]

# Top 5 get cross-window dynamics (trend + max_change)
DYN_VARS = MEAN_VARS[:5]

# Top 3 get within-window std
STD_VARS = MEAN_VARS[:3]

# Cross-variable ratios at window level
RATIO_DEFS = [
    ('Sugar.feed.rate.Fs.L.h.', 'Agitator.RPM.RPM.RPM.', 'feed_per_rpm'),
    ('Aeration.rate.Fg.L.h.', 'Agitator.RPM.RPM.RPM.', 'air_per_rpm'),
]


def robust(arr):
    a = arr.astype(float)
    a = a[~np.isnan(a) & ~np.isinf(a)]
    return a


def extract_features(df):
    grouped = df.groupby(['batch_id', 'window_pct'])

    window_features = []
    for (batch, window), group in grouped:
        feat = {'batch_id': batch, 'window_pct': window}

        # Window means
        for col in MEAN_VARS:
            if col in group.columns:
                v = robust(group[col].values)
                feat[f'{col}__mean'] = np.mean(v) if len(v) > 0 else 0.0

        # Within-window std
        for col in STD_VARS:
            if col in group.columns:
                v = robust(group[col].values)
                feat[f'{col}__std'] = np.std(v) if len(v) > 1 else 0.0

        # Cross-variable ratios
        for num_col, den_col, name in RATIO_DEFS:
            if num_col in group.columns and den_col in group.columns:
                n = robust(group[num_col].values)
                d = robust(group[den_col].values)
                feat[name] = (np.mean(n) / (abs(np.mean(d)) + 1e-8)) if len(n) > 0 and len(d) > 0 else 0.0
            else:
                feat[name] = 0.0

        window_features.append(feat)

    # Pivot to batch-level
    df_w = pd.DataFrame(window_features)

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

        def add_features(col, with_dyn=False):
            vals = get_vals(col)
            for i, w in enumerate([5, 10, 20, 35]):
                feat[f'{col}_w{w}'] = vals[i]

            if with_dyn and np.std(vals) > 1e-8:
                x = np.array([5, 10, 20, 35])
                feat[f'{col}_trend'] = np.polyfit(x, vals, 1)[0]
                feat[f'{col}_max_change'] = np.max(np.abs(np.diff(vals)))
            elif with_dyn:
                feat[f'{col}_trend'] = 0.0
                feat[f'{col}_max_change'] = 0.0

        # Means: all vars window values, DYN_VARS get dynamics too
        for col in MEAN_VARS:
            base = f'{col}__mean'
            if base in df_w.columns:
                add_features(base, with_dyn=(col in DYN_VARS))

        # Std: window values only
        for col in STD_VARS:
            base = f'{col}__std'
            if base in df_w.columns:
                add_features(base, with_dyn=False)

        # Ratios: window values + dynamics
        for _, _, name in RATIO_DEFS:
            if name in df_w.columns:
                add_features(name, with_dyn=True)

        results.append(feat)

    features = pd.DataFrame(results)

    # Control type one-hot
    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id', how='left')
    ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=['control_type'])

    # Add sample_id
    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')

    cols = ['sample_id', 'batch_id'] + [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    features = features[cols]

    # Robustness
    fc = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    features[fc] = features[fc].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e6, 1e6)

    return features
