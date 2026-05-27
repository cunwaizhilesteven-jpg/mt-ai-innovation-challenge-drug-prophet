"""
v42_v40_plus_offline: v40's 33 physics features + carefully selected offline variables.

From v41 failure (4.322 with 101 features):
- Too many features (101) → overfitting pressure
- W5 stats for every variable was too noisy
- Many process variables only add noise (O2 off-gas, Vessel Wt, etc.)

v42 strategy:
1. v40's 33 physics features (proven best) — UNCHANGED
2. Add ONLY: Offline variables (NH3, Biomass, Substrate, PAA) at W35 only (no trend/nl)
3. Keep the rest of v40 exactly the same
Target: ~37 features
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
        NH3_off = 'NH_3.concentration.off.line.NH3_offline.NH3..g.L...1...'
        X_off = 'Offline.Biomass.concentratio.X_offline.X.g.L...1...'
        S_off = 'Substrate.concentration.S.g.L.'
        PAA_off = 'PAA.concentration.offline.PAA_offline.PAA..g.L...1...'

        # ── Physics ratios (same as v40) ──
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
        cs = wmean(SF); co = wmean(Oil)
        feat['ci'] = cs + 0.5 * co
        
        # DO slope
        do6 = robust(group[DO2].values)
        if len(do6) > 1 and np.std(t[:len(do6)]) > 1e-10:
            feat['ds'] = np.polyfit(t[:len(do6)], do6, 1)[0]
        else:
            feat['ds'] = 0.0

        # ── Offline variables at this window (just the mean, no fancy stats) ──
        for col_name, short_name in [(NH3_off, 'nh3'), (X_off, 'x'), (S_off, 's'), (PAA_off, 'paa')]:
            if col_name in group.columns:
                v = robust(group[col_name].values)
                if len(v) > 0:
                    feat[f'{short_name}_mean'] = float(np.mean(v))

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

    # Sample IDs
    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')

    final_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    print(f"  v42: {len(final_feat_cols)} features")
    return features
