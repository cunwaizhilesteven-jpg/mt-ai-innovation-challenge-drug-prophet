"""
v40_v39_trimmed = v39's best features without W5 (too noisy) and without _nl if harmful.

v39 added W5 and _nl (deviation from linear). Let's test:
- Keep W35 + trend + _nl
- Drop W5
- Should be ~33 features instead of 43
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
    grouped = df.groupby(['batch_id', 'window_pct'])
    window_features = []

    for (batch, window), group in grouped:
        feat = {'batch_id': batch, 'window_pct': window}
        t = group['t_rel'].values if 't_rel' in group.columns else np.arange(len(group))
        
        # Recency weights
        if len(t) > 1:
            nt = (t - t[0]) / (t[-1] - t[0] + 1e-8)
            w = np.exp(nt)
            w = w / w.sum()
        else:
            w = np.ones_like(t, dtype=float) / max(len(t), 1)

        def wmean(col_name):
            v = robust(group[col_name].values) if col_name in group.columns else np.array([])
            if len(v) == 0: return 0.0
            if len(v) != len(w): return float(np.mean(v))
            return float(np.average(v, weights=w))

        has_DO = 'Dissolved.oxygen.concentration.DO2.mg.L.' in group.columns
        has_OUR = 'Oxygen.Uptake.Rate.OUR..g.min...1...' in group.columns
        has_Fb = 'Base.flow.rate.Fb.L.h.' in group.columns
        has_SF = 'Sugar.feed.rate.Fs.L.h.' in group.columns
        has_Fa = 'Acid.flow.rate.Fa.L.h.' in group.columns
        has_Fg = 'Aeration.rate.Fg.L.h.' in group.columns
        has_RPM = 'Agitator.RPM.RPM.RPM.' in group.columns
        has_CO2 = 'CO2..production.rate.CERT.g.min...1...' in group.columns
        has_T = 'Temperature.T.K.' in group.columns
        has_Fh = 'Heating.water.flow.rate.Fh.L.h.' in group.columns
        has_Fc = 'Heating.cooling.water.flow.rate.Fc.L.h.' in group.columns
        has_Oil = 'Oil.flow.Foil.L.hr.' in group.columns

        if has_SF and has_Fb:
            feat['fb'] = wmean('Sugar.feed.rate.Fs.L.h.') / (wmean('Base.flow.rate.Fb.L.h.') + 1e-8)
        if has_OUR and has_DO:
            feat['od'] = wmean('Oxygen.Uptake.Rate.OUR..g.min...1...') / (wmean('Dissolved.oxygen.concentration.DO2.mg.L.') + 1e-8)
        if has_SF and has_DO:
            feat['sd'] = wmean('Sugar.feed.rate.Fs.L.h.') / (wmean('Dissolved.oxygen.concentration.DO2.mg.L.') + 1e-8)
        if has_OUR and has_Fg:
            feat['oa'] = wmean('Oxygen.Uptake.Rate.OUR..g.min...1...') / (wmean('Aeration.rate.Fg.L.h.') + 1e-8)
        if has_CO2 and has_OUR:
            feat['rq'] = wmean('CO2..production.rate.CERT.g.min...1...') / (wmean('Oxygen.Uptake.Rate.OUR..g.min...1...') + 1e-8)
        if has_RPM and has_DO:
            feat['rd'] = wmean('Agitator.RPM.RPM.RPM.') / (wmean('Dissolved.oxygen.concentration.DO2.mg.L.') + 1e-8)
        if has_Fb and has_Fa:
            feat['ba'] = wmean('Base.flow.rate.Fb.L.h.') / (abs(wmean('Acid.flow.rate.Fa.L.h.')) + 1e-8)
        if has_Fh and has_Fc:
            fh = wmean('Heating.water.flow.rate.Fh.L.h.')
            fc = wmean('Heating.cooling.water.flow.rate.Fc.L.h.')
            feat['hn'] = fh - fc
        if has_T:
            temp = robust(group['Temperature.T.K.'].values)
            feat['ts'] = np.std(temp) if len(temp) > 1 else 0.0
        if has_SF and has_Oil:
            cs = wmean('Sugar.feed.rate.Fs.L.h.')
            co = wmean('Oil.flow.Foil.L.hr.')
            feat['ci'] = cs + 0.5 * co
        if has_DO:
            do6 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            if len(do6) > 1:
                tt = t[:len(do6)]
                if np.std(tt) > 1e-10:
                    feat['ds'] = np.polyfit(tt, do6, 1)[0]
                else:
                    feat['ds'] = 0.0

        window_features.append(feat)

    df_w = pd.DataFrame(window_features).fillna(0.0)
    base_names = [c for c in df_w.columns if c not in ['batch_id', 'window_pct']]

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

        for col in base_names:
            vals = get_vals(col)
            feat[f'{col}_35'] = vals[-1]  # W35
            if np.std(vals) > 1e-8:
                xp = np.array([5, 10, 20, 35])
                if np.std(xp) > 0 and np.std(vals) > 0:
                    coeff = np.polyfit(xp, vals, 1)[0]
                    feat[f'{col}_tr'] = coeff
                    # Non-linearity
                    mean_v = np.mean(vals)
                    linear_proj = coeff * 35 + (mean_v - coeff * np.mean(xp))
                    feat[f'{col}_nl'] = vals[-1] - linear_proj

        results.append(feat)

    features = pd.DataFrame(results).fillna(0.0)
    fc = [c for c in features.columns if c not in ['batch_id']]
    features[fc] = features[fc].replace([np.inf, -np.inf], 0.0).clip(-1e6, 1e6)

    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id', how='left')
    ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=['control_type'])

    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')

    final_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    print(f"  v40: {len(final_feat_cols)} features")
    return features
