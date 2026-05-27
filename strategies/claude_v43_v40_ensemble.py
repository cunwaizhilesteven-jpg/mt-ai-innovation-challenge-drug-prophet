"""
v43_v40_ensemble: v40 features + different LGB params as an ensemble.

The key insight: v40 has 33 good features but the model struggles with 
45 batches. 5-fold cross-validation means each fold has ~9 batches in test.
The real test-time scenario is different — we predict on new batches.

Potential breakthrough: 
1. Train with MORE trees and very aggressive early stopping (5 rounds)
2. Or train with LESS regularization and use full ensemble

Actually, the REAL breakthrough is to recognize that we have 180 samples
(45 batches × 4 windows) BUT only 45 unique batches. Each batch has 4 copies.
The folds split by BATCH, so each test fold has ~9 batches × 4 = 36 samples.

With only 9 test batches per fold, the variance comes from WHICH batches
are in test. That's not fixable with feature engineering.

So the real strategy: make features that are as expressive as possible
WITHIN each batch, extracting ALL information from the batch-specific time series.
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
        
        if len(t) > 1:
            nt = (t - t[0]) / (t[-1] - t[0] + 1e-8)
            w = np.exp(nt); w = w / w.sum()
        else:
            w = np.ones_like(t, dtype=float) / max(len(t), 1)

        def wmean(col_name):
            v = robust(group[col_name].values) if col_name in group.columns else np.array([])
            if len(v) == 0: return 0.0
            if len(v) != len(w): return float(np.mean(v))
            return float(np.average(v, weights=w))

        DO2 = 'Dissolved.oxygen.concentration.DO2.mg.L.'
        OUR = 'Oxygen.Uptake.Rate.OUR..g.min...1...'
        Fb = 'Base.flow.rate.Fb.L.h.'
        SF = 'Sugar.feed.rate.Fs.L.h.'
        Fa = 'Acid.flow.rate.Fa.L.h.'
        RPM = 'Agitator.RPM.RPM.RPM.'
        CO2 = 'CO2..production.rate.CERT.g.min...1...'
        Fh = 'Heating.water.flow.rate.Fh.L.h.'
        Fc = 'Heating.cooling.water.flow.rate.Fc.L.h.'
        Oil = 'Oil.flow.Foil.L.hr.'
        T = 'Temperature.T.K.'
        Fg = 'Aeration.rate.Fg.L.h.'

        # Physics ratios (same as v40)
        feat['fb'] = wmean(SF) / (wmean(Fb) + 1e-8)
        feat['od'] = wmean(OUR) / (wmean(DO2) + 1e-8)
        feat['sd'] = wmean(SF) / (wmean(DO2) + 1e-8)
        feat['oa'] = wmean(OUR) / (wmean(Fg) + 1e-8)
        feat['rq'] = wmean(CO2) / (wmean(OUR) + 1e-8)
        feat['rd'] = wmean(RPM) / (wmean(DO2) + 1e-8)
        feat['ba'] = wmean(Fb) / (abs(wmean(Fa)) + 1e-8)
        feat['hn'] = wmean(Fh) - wmean(Fc)
        temp = robust(group[T].values)
        feat['ts'] = np.std(temp) if len(temp) > 1 else 0.0
        cs2 = wmean(SF); co2 = wmean(Oil)
        feat['ci'] = cs2 + 0.5 * co2
        do6 = robust(group[DO2].values)
        if len(do6) > 1 and np.std(t[:len(do6)]) > 1e-10:
            feat['ds'] = np.polyfit(t[:len(do6)], do6, 1)[0]
        else:
            feat['ds'] = 0.0

        # NEW: More expressive features per window
        
        # 1. OUR/SF/Fb/DO acceleration and deceleration
        for col_name, short in [(OUR, 'our'), (SF, 'sf'), (DO2, 'do')]:
            v = robust(group[col_name].values)
            if len(v) >= 5:
                tt = t[:len(v)]
                if np.std(tt) > 1e-10:
                    coeffs = np.polyfit(tt, v, 2)
                    feat[f'{short}_ac'] = coeffs[0]  # quadratic term = acceleration
        
        # 2. Cumulative values (area under curve)
        for col_name, short in [(OUR, 'our'), (SF, 'sf'), (CO2, 'cer'), (DO2, 'do'),
                                 (Fb, 'fb'), (Fh, 'fh'), (RPM, 'rpm')]:
            v = robust(group[col_name].values)
            if len(v) > 1:
                tt = t[:len(v)]
                auc = np.trapz(v, tt) if np.std(tt) > 1e-10 else 0.0
                feat[f'{short}_au'] = float(auc) / (len(v) + 1e-8)  # normalized by sample count

        # 3. Minimum and maximum (capture extremes)
        for col_name, short in [(DO2, 'do'), (OUR, 'our')]:
            v = robust(group[col_name].values)
            if len(v) > 0:
                feat[f'{short}_mn'] = float(np.min(v))
                feat[f'{short}_mx'] = float(np.max(v))
                feat[f'{short}_rg'] = float(np.max(v) - np.min(v))

        # 4. Dot product with linear ramp (captures temporal skew)
        for col_name, short in [(OUR, 'our'), (DO2, 'do'), (SF, 'sf'), (RPM, 'rpm')]:
            v = robust(group[col_name].values)
            if len(v) > 2:
                ramp = np.linspace(-1, 1, len(v))
                feat[f'{short}_dp'] = float(np.dot(v - np.mean(v), ramp)) / (len(v) + 1e-8)
        
        # 5. Sugar consumption efficiency (OUR / SF ratio with nonlinearity)
        our_s = robust(group[OUR].values)
        sf_s = robust(group[SF].values)
        if len(our_s) > 0 and len(sf_s) > 0:
            min_len = min(len(our_s), len(sf_s))
            if min_len > 0:
                ratio_arr = our_s[:min_len] / (sf_s[:min_len] + 1e-8)
                feat['ose'] = float(np.mean(ratio_arr))
        
        # 6. DO recovery: max - min DO relative to range
        do_arr_w = robust(group[DO2].values)
        if len(do_arr_w) > 3:
            do_range = np.max(do_arr_w) - np.min(do_arr_w)
            if do_range > 1e-8:
                # How much does DO rise from its min?
                feat['do_re'] = float((do_arr_w[-1] - np.min(do_arr_w)) / do_range)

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
            feat[f'{col}_35'] = vals[-1]
            if np.std(vals) > 1e-8:
                xp = np.array([5, 10, 20, 35])
                if np.std(xp) > 0 and np.std(vals) > 0:
                    coeff = np.polyfit(xp, vals, 1)[0]
                    feat[f'{col}_tr'] = coeff
                    mean_v = np.mean(vals)
                    linear_proj = coeff * 35 + (mean_v - coeff * np.mean(xp))
                    feat[f'{col}_nl'] = vals[-1] - linear_proj

        results.append(feat)

    features = pd.DataFrame(results).fillna(0.0)
    fc = [c for c in features.columns if c not in ['batch_id']]
    features[fc] = features[fc].replace([np.inf, -np.inf], 0.0).clip(-1e6, 1e6)

    # Control type dummies
    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id', how='left')
    ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=['control_type'])

    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')

    final_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    print(f"  v43: {len(final_feat_cols)} features")
    return features