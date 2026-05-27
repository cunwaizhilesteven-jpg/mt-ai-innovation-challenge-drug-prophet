"""
v38_physics_refined: Pure physics ratios, better aggregation.

From ablation: Raman, TV/peak, and control dummies ALL hurt.
Physics ratios are the only thing that matter.

Better approach:
- t_rel-weighted means within each window
- W35 only (latest window is most informative for endpoint prediction)
- No trends (they're noisy with only 4 windows)
- Use 2nd-order polynomial for the DO curvature within W35
"""
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
             'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.',
             'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def robust(arr):
    a = np.asarray(arr, dtype=float)
    return a[~np.isnan(a) & ~np.isinf(a)]

def extract_features(df):
    process_cols = [c for c in df.columns if c not in SKIP + LEAKAGE + REFERENCE and not c.startswith('spc_')]
    process_cols = [c for c in process_cols if c not in LEAKAGE and c not in REFERENCE]
    
    # Only W35 matters for endpoint prediction
    w35 = df[df['window_pct'] == 35].copy()
    
    features_list = []
    for batch in w35['batch_id'].unique():
        batch_df = w35[w35['batch_id'] == batch]
        if batch_df.empty:
            continue
        
        t = batch_df['t_rel'].values.astype(float) if 't_rel' in batch_df.columns else np.arange(len(batch_df))
        
        # Recency-weighted average
        if len(t) > 1 and t[-1] > t[0]:
            w = np.exp((t - t[0]) / (t[-1] - t[0] + 1e-8))
        else:
            w = np.ones_like(t)
        w = w / w.sum()
        
        def wmean(col_name):
            v = robust(batch_df[col_name].values) if col_name in batch_df.columns else np.array([])
            if len(v) == 0: return 0.0
            # Align with weights
            if len(v) != len(w):
                return float(np.mean(v))
            return float(np.average(v, weights=w[:len(v)]))
        
        def slope(col_name):
            if col_name not in batch_df.columns: return 0.0
            v = batch_df[col_name].values.astype(float)
            mask = ~np.isnan(v) & ~np.isinf(v) & ~np.isnan(t[:len(v)])
            n = mask.sum()
            if n < 2: return 0.0
            tt = t[mask]
            vv = v[mask]
            if np.std(tt) < 1e-10: return 0.0
            return float(np.polyfit(tt, vv, 1)[0])
        
        def p2_curvature(col_name):
            """2nd order polynomial curvature (acceleration)."""
            if col_name not in batch_df.columns: return 0.0
            v = batch_df[col_name].values.astype(float)
            mask = ~np.isnan(v) & ~np.isinf(v) & ~np.isnan(t[:len(v)])
            n = mask.sum()
            if n < 3: return 0.0
            tt = t[mask]
            vv = v[mask]
            if np.std(tt) < 1e-10: return 0.0
            p = np.polyfit(tt, vv, 2)
            # curvature = abs(2 * p[0]) / (1 + (2*p[0]*tt + p[1])**2)**1.5
            # Simpler: just use the quadratic coefficient as acceleration proxy
            return float(p[0])
        
        def total_variation(col_name):
            """TV within the W35 window only (NOT cross-window)."""
            if col_name not in batch_df.columns: return 0.0
            v = robust(batch_df[col_name].values)
            if len(v) < 3: return 0.0
            return float(np.sum(np.abs(np.diff(v))) / (len(v) - 1))
        
        f = {'batch_id': batch}
        
        has_DO = 'Dissolved.oxygen.concentration.DO2.mg.L.' in batch_df.columns
        has_OUR = 'Oxygen.Uptake.Rate.OUR..g.min...1...' in batch_df.columns
        has_Fb = 'Base.flow.rate.Fb.L.h.' in batch_df.columns
        has_SF = 'Sugar.feed.rate.Fs.L.h.' in batch_df.columns
        has_Fa = 'Acid.flow.rate.Fa.L.h.' in batch_df.columns
        has_Fg = 'Aeration.rate.Fg.L.h.' in batch_df.columns
        has_RPM = 'Agitator.RPM.RPM.RPM.' in batch_df.columns
        has_CO2 = 'CO2..production.rate.CERT.g.min...1...' in batch_df.columns
        has_T = 'Temperature.T.K.' in batch_df.columns
        has_Fh = 'Heating.water.flow.rate.Fh.L.h.' in batch_df.columns
        has_Fc = 'Heating.cooling.water.flow.rate.Fc.L.h.' in batch_df.columns
        has_Oil = 'Oil.flow.Foil.L.hr.' in batch_df.columns
        
        # ── Physics ratios at W35 (time-weighted) ──
        if has_SF and has_Fb:
            ms = wmean('Sugar.feed.rate.Fs.L.h.')
            mb = wmean('Base.flow.rate.Fb.L.h.')
            f['fb'] = ms / (mb + 1e-8)
        if has_OUR and has_DO:
            mo = wmean('Oxygen.Uptake.Rate.OUR..g.min...1...')
            md = wmean('Dissolved.oxygen.concentration.DO2.mg.L.')
            f['od'] = mo / (md + 1e-8)
        if has_SF and has_DO:
            ms2 = wmean('Sugar.feed.rate.Fs.L.h.')
            md2 = wmean('Dissolved.oxygen.concentration.DO2.mg.L.')
            f['sd'] = ms2 / (md2 + 1e-8)
        if has_OUR and has_Fg:
            mo3 = wmean('Oxygen.Uptake.Rate.OUR..g.min...1...')
            mg = wmean('Aeration.rate.Fg.L.h.')
            f['oa'] = mo3 / (mg + 1e-8)
        if has_CO2 and has_OUR:
            mc = wmean('CO2..production.rate.CERT.g.min...1...')
            mo4 = wmean('Oxygen.Uptake.Rate.OUR..g.min...1...')
            f['rq'] = mc / (mo4 + 1e-8)
        if has_RPM and has_DO:
            mr = wmean('Agitator.RPM.RPM.RPM.')
            md5 = wmean('Dissolved.oxygen.concentration.DO2.mg.L.')
            f['rd'] = mr / (md5 + 1e-8)
        if has_Fb and has_Fa:
            mb2 = wmean('Base.flow.rate.Fb.L.h.')
            ma = wmean('Acid.flow.rate.Fa.L.h.')
            f['ba'] = mb2 / (abs(ma) + 1e-8)
        if has_Fh and has_Fc:
            fh = wmean('Heating.water.flow.rate.Fh.L.h.')
            fc = wmean('Heating.cooling.water.flow.rate.Fc.L.h.')
            f['hn'] = fh - fc
        if has_T:
            f['ts'] = np.std(robust(batch_df['Temperature.T.K.'].values))
        if has_SF and has_Oil:
            cs = wmean('Sugar.feed.rate.Fs.L.h.')
            co = wmean('Oil.flow.Foil.L.hr.')
            f['ci'] = cs + 0.5 * co
        if has_DO:
            f['ds'] = slope('Dissolved.oxygen.concentration.DO2.mg.L.')
            f['dc'] = p2_curvature('Dissolved.oxygen.concentration.DO2.mg.L.')
            f['dt'] = total_variation('Dissolved.oxygen.concentration.DO2.mg.L.')
        if has_OUR:
            f['os'] = slope('Oxygen.Uptake.Rate.OUR..g.min...1...')
            f['ot'] = total_variation('Oxygen.Uptake.Rate.OUR..g.min...1...')
        
        features_list.append(f)
    
    features = pd.DataFrame(features_list).fillna(0.0)
    fc = [c for c in features.columns if c not in ['batch_id']]
    features[fc] = features[fc].replace([np.inf, -np.inf], 0.0).clip(-1e6, 1e6)
    
    # Control type (keep them since orchestrator uses per-ctrl modeling)
    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id', how='left')
    ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=['control_type'])
    
    # Sample IDs
    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')
    
    final_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    print(f"  v38: {len(final_feat_cols)} features")
    return features
