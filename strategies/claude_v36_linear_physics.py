"""
v36_linear_physics

Key insight from v35: 23 features of pure physics ratios beat 67 features.
Now go further:
  1. Use Ridge regression instead of LightGBM for 45-batch regime
  2. Better window aggregation: use t_rel-weighted averages instead of simple means
  3. Add ratio * trend interaction (captures acceleration/deceleration of metabolism)
  4. All features go through strict dimensionality control (< 25 total)
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
             'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.',
             'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def process_window(group):
    """Extract meaningful features from a single window of data."""
    has = {k: k in group.columns for k in ['DO', 'OUR', 'Fb', 'Fa', 'Fs', 'Fg', 'RPM', 'CO2', 'T', 'Fh', 'Fc', 'Oil']}
    colmap = {
        'DO': 'Dissolved.oxygen.concentration.DO2.mg.L.',
        'OUR': 'Oxygen.Uptake.Rate.OUR..g.min...1...',
        'Fb': 'Base.flow.rate.Fb.L.h.',
        'Fa': 'Acid.flow.rate.Fa.L.h.',
        'Fs': 'Sugar.feed.rate.Fs.L.h.',
        'Fg': 'Aeration.rate.Fg.L.h.',
        'RPM': 'Agitator.RPM.RPM.RPM.',
        'CO2': 'CO2..production.rate.CERT.g.min...1...',
        'T': 'Temperature.T.K.',
        'Fh': 'Heating.water.flow.rate.Fh.L.h.',
        'Fc': 'Heating.cooling.water.flow.rate.Fc.L.h.',
        'Oil': 'Oil.flow.Foil.L.hr.',
    }
    
    # Get t_rel for weighted averaging
    t = group['t_rel'].values.astype(float) if 't_rel' in group.columns else np.arange(len(group))
    # Weight by recency: later timepoints matter more for fermentation endpoints
    w = np.exp(t / (t[-1] + 1e-8))
    w = w / w.sum()
    
    def wmean(col_name):
        if col_name not in group.columns:
            return np.nan
        v = group[col_name].values.astype(float)
        mask = ~np.isnan(v) & ~np.isinf(v)
        if mask.sum() == 0:
            return 0.0
        return np.average(v[mask], weights=w[mask]) if w[mask].sum() > 0 else np.mean(v[mask])
    
    def slope(col_name):
        if col_name not in group.columns:
            return np.nan
        v = group[col_name].values.astype(float)
        mask = ~np.isnan(v) & ~np.isinf(v) & ~np.isnan(t)
        if mask.sum() < 2 or np.std(t[mask]) < 1e-10:
            return 0.0
        return np.polyfit(t[mask], v[mask], 1)[0]
    
    def std_val(col_name):
        if col_name not in group.columns:
            return np.nan
        v = group[col_name].values.astype(float)
        mask = ~np.isnan(v) & ~np.isinf(v)
        return np.std(v[mask]) if mask.sum() > 1 else 0.0
    
    f = {}
    
    # Mean values (time-weighted)
    for abbr, col in colmap.items():
        if has[abbr]:
            f[f'm_{abbr}'] = wmean(col)
    
    # Slopes
    for abbr, col in colmap.items():
        if has[abbr] and abbr in ['DO', 'OUR', 'Fs', 'CO2', 'T']:
            f[f's_{abbr}'] = slope(col)
    
    # Std dev (stability)
    if has['DO']:
        f['std_DO'] = std_val(colmap['DO'])
    if has['T']:
        f['std_T'] = std_val(colmap['T'])
    
    # Physics ratios (v35's proven set)
    if has['Fs'] and has['Fb']:
        ms = wmean(colmap['Fs'])
        mb = wmean(colmap['Fb'])
        f['feed_base'] = ms / (mb + 1e-8)
    if has['OUR'] and has['DO']:
        mo = wmean(colmap['OUR'])
        md = wmean(colmap['DO'])
        f['our_do'] = mo / (md + 1e-8)
    if has['Fs'] and has['DO']:
        ms2 = wmean(colmap['Fs'])
        md2 = wmean(colmap['DO'])
        f['sugar_do'] = ms2 / (md2 + 1e-8)
    if has['OUR'] and has['Fg']:
        mo3 = wmean(colmap['OUR'])
        mg = wmean(colmap['Fg'])
        f['our_aer'] = mo3 / (mg + 1e-8)
    if has['CO2'] and has['OUR']:
        mc = wmean(colmap['CO2'])
        mo4 = wmean(colmap['OUR'])
        f['rq'] = mc / (mo4 + 1e-8)
    if has['RPM'] and has['DO']:
        mr = wmean(colmap['RPM'])
        md5 = wmean(colmap['DO'])
        f['rpm_do'] = mr / (md5 + 1e-8)
    if has['Fb'] and has['Fa']:
        mb2 = wmean(colmap['Fb'])
        ma = wmean(colmap['Fa'])
        f['base_acid'] = mb2 / (abs(ma) + 1e-8)
    if has['Fh'] and has['Fc']:
        mh = wmean(colmap['Fh'])
        mc2 = wmean(colmap['Fc'])
        ml = min(len(group[colmap['Fh']]), len(group[colmap['Fc']]))
        f['heat_net'] = mh - mc2
    
    # Carbon input
    if has['Fs']:
        carbon = wmean(colmap['Fs'])
        if has['Oil']:
            carbon += 0.5 * wmean(colmap['Oil'])
        f['carbon_in'] = carbon
    
    return f

def extract_features(df):
    # Process each window
    grouped = df.groupby(['batch_id', 'window_pct'], group_keys=False)
    window_dfs = []
    
    for (batch, wp), group in grouped:
        feats = process_window(group)
        feats['batch_id'] = batch
        feats['window_pct'] = wp
        window_dfs.append(feats)
    
    df_w = pd.DataFrame(window_dfs).fillna(0.0)
    base_cols = [c for c in df_w.columns if c not in ['batch_id', 'window_pct']]
    
    # Aggregate across windows
    results = []
    for batch in df_w['batch_id'].unique():
        bd = df_w[df_w['batch_id'] == batch].set_index('window_pct')
        feat = {'batch_id': batch}
        
        for col in base_cols:
            # Get values at each window (fill missing with 0)
            vals = np.array([bd.loc[w, col] if w in bd.index else 0.0 for w in [5, 10, 20, 35]])
            vals = np.nan_to_num(vals, nan=0.0)
            
            # Only W35 + trend
            feat[f'{col}_w35'] = vals[-1]
            if np.std(vals) > 1e-8:
                xp = np.array([5, 10, 20, 35])
                if np.std(xp) > 0 and np.std(vals) > 0:
                    coeffs = np.polyfit(xp, vals, 1)
                    feat[f'{col}_tr'] = coeffs[0]
        
        results.append(feat)
    
    features = pd.DataFrame(results).fillna(0.0)
    
    # Replace infs and clip
    fc = [c for c in features.columns if c not in ['batch_id']]
    features[fc] = features[fc].replace([np.inf, -np.inf], 0.0).clip(-1e6, 1e6)
    
    # Control type
    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id', how='left')
    ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=['control_type'])
    
    # Sample IDs
    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')
    
    final_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    print(f"  v36: {len(final_feat_cols)} features")
    return features
