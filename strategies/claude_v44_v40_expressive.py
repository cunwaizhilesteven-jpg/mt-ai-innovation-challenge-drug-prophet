"""
v44_v40_expressive: v40 features + new expressive features with CORRECT column names.

Last attempt proved v10_enhanced + v40 doesn't work (too many features, noise).
v40 = 33 features = optimal.
Breaking through: need to replace the LEAST useful v40 features with MORE useful ones.

Key hypothesis: The _5 (W5) features are the weakest (too early to predict endpoint).
Replace _5 features with:
1. AUC (area under curve) normalized — captures cumulative metabolic activity
2. Acceleration (2nd derivative) — captures metabolic inflection points
3. DO recovery ratio — captures oxygen dynamics
4. Temporal skew (dot product with ramp) — captures asymmetry
5. Minimum DO per window — captures oxygen starvation events
"""
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
             'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.',
             'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

# Actual column names in the data
DO2 = 'Dissolved.oxygen.concentration.DO2.mg.L.'
OUR = 'Oxygen.Uptake.Rate.OUR..g.min...1...'
Fb = 'Base.flow.rate.Fb.L.h.'
SF = 'Sugar.feed.rate.Fs.L.h.'
Fa = 'Acid.flow.rate.Fa.L.h.'
RPM = 'Agitator.RPM.RPM.RPM.'
CER = 'Carbon.evolution.rate.CER.g.h.'
Fh = 'Heating.water.flow.rate.Fh.L.h.'
Fc = 'Heating.cooling.water.flow.rate.Fc.L.h.'
Oil = 'Oil.flow.Foil.L.hr.'
T = 'Temperature.T.K.'
Fg = 'Aeration.rate.Fg.L.h.'
CO2out = 'carbon.dioxide.percent.in.off.gas.CO2outgas...'

RATIO_COLS = ['fb', 'od', 'sd', 'oa', 'rq', 'rd', 'ba', 'hn', 'ts', 'ci', 'ds']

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

        def wmean(col):
            v = robust(group[col].values) if col in group.columns else np.array([])
            if len(v) == 0: return 0.0
            if len(v) != len(w): return float(np.mean(v))
            return float(np.average(v, weights=w))

        def poly_coeff(col, deg):
            """Polynomial coefficient; deg=1 for slope, deg=2 for acceleration."""
            if col not in group.columns: return 0.0
            v = robust(group[col].values)
            if len(v) <= deg: return 0.0
            tt = t[:len(v)]
            if np.std(tt) < 1e-10: return 0.0
            try:
                coeffs = np.polyfit(tt, v, deg)
                return float(coeffs[0])
            except:
                return 0.0

        # ── Physics ratios (v40's core) ──
        feat['fb'] = wmean(SF) / (wmean(Fb) + 1e-8)
        feat['od'] = wmean(OUR) / (wmean(DO2) + 1e-8)
        feat['sd'] = wmean(SF) / (wmean(DO2) + 1e-8)
        feat['oa'] = wmean(OUR) / (wmean(Fg) + 1e-8)
        feat['rq'] = wmean(CER) / (wmean(OUR) + 1e-8)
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

        # ── NEW: Expressive features ──
        
        # 1. OUR acceleration (2nd derivative)
        feat['our_ac'] = poly_coeff(OUR, 2)  # quadratic term
        
        # 2. AUC-normalized for key variables
        for col_name, short in [(OUR, 'our'), (SF, 'sf'), (CER, 'cer'),
                                 (DO2, 'do'), (Fb, 'fb'), (RPM, 'rpm')]:
            v = robust(group[col_name].values)
            if len(v) > 2:
                tt = t[:len(v)]
                if np.std(tt) > 1e-10:
                    auc = float(np.trapz(v, tt))
                    feat[f'{short}_au'] = auc / (len(v) + 1e-8)  # normalized by count

        # 3. DO minimum and range (oxygen dynamics)
        do_arr = robust(group[DO2].values)
        if len(do_arr) > 3:
            feat['do_mn'] = float(np.min(do_arr))
            feat['do_rg'] = float(np.max(do_arr) - np.min(do_arr))
            # DO recovery ratio
            do_range = feat.get('do_rg', 0.0)
            if do_range > 1e-8:
                feat['do_re'] = float((do_arr[-1] - np.min(do_arr)) / do_range)
        
        # 4. OUR temporal skew (asymmetry)
        our_arr = robust(group[OUR].values)
        if len(our_arr) > 3:
            ramp = np.linspace(-1, 1, len(our_arr))
            center = np.mean(our_arr)
            feat['our_dp'] = float(np.dot(our_arr - center, ramp)) / (len(our_arr) + 1e-8)
        
        # 5. Sugar efficiency: OUR mean / SF mean
        our_s2 = wmean(OUR); sf_s2 = wmean(SF)
        feat['ose'] = our_s2 / (sf_s2 + 1e-8)
        
        # 6. CO2/O2 ratio in off-gas
        o2off_arr = robust(group['Oxygen.in.percent.in.off.gas.O2.O2......'].values) if 'Oxygen.in.percent.in.off.gas.O2.O2......' in group.columns else np.array([])
        co2off_arr = robust(group[CO2out].values) if CO2out in group.columns else np.array([])
        if len(o2off_arr) > 0 and len(co2off_arr) > 0:
            min_len = min(len(o2off_arr), len(co2off_arr))
            if min_len > 0:
                offgas_ratio = co2off_arr[:min_len] / (o2off_arr[:min_len] + 1e-8)
                feat['og_r'] = float(np.mean(offgas_ratio))
        
        # 7. OUR peak: max deviation from mean
        our_arr2 = robust(group[OUR].values)
        if len(our_arr2) > 0:
            feat['our_mx'] = float(np.max(our_arr2))
        
        # 8. SF max change rate
        sf_arr2 = robust(group[SF].values)
        if len(sf_arr2) >= 3:
            diffs = np.diff(sf_arr2)
            feat['sf_mc'] = float(np.max(np.abs(diffs)))
        
        # 9. CER slope
        feat['cer_sl'] = poly_coeff(CER, 1)
        
        # 10. Fb slope
        feat['fb_sl'] = poly_coeff(Fb, 1)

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

        # NEW: DO minimum across ALL windows (lowest DO at any point in the batch)
        do_windows = []
        for w in [5, 10, 20, 35]:
            wd = bd[bd['window_pct'] == w]
            if len(wd) > 0 and 'do_mn_35' in wd.columns:
                v = wd['do_mn_35'].values[0]
                if not np.isnan(v) and not np.isinf(v):
                    do_windows.append(v)
        if len(do_windows) > 0:
            feat['do_min_all'] = np.min(do_windows)

        results.append(feat)

    features = pd.DataFrame(results).fillna(0.0)
    fc = [c for c in features.columns if c not in ['batch_id']]
    features[fc] = features[fc].replace([np.inf, -np.inf], 0.0).clip(-1e6, 1e6)

    # Control type dummies (removed — they hurt performance)
    # No ctrl dummies

    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')

    final_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    print(f"  v44: {len(final_feat_cols)} features")
    return features
