"""
v45_v40_plus_47: v40's 33 features + 47 new expressive features = 80 max.

From v44 (84 features, exceeding limit by 4):
- Bottom features were sf_au_tr/nl and sf_mc_35/nl (all sugar-feed related, near-zero importance)
- Top features remain fb/od physics ratios — CONFIRMED as most important
- OUR acceleration (our_ac_35) was in top-10 — promising new feature

NEW: Tightly curated to stay ≤80.
Replace: 11 v40 features (the _5 W5 features) + keep the 22 most important
Add: carefully selected expressive features (max 47)

What W5 features exist: 
fb_5, od_5, sd_5, oa_5, rq_5, rd_5, ba_5, hn_5, ts_5, ci_5, ds_5 = 11 features
These are W5 (early fermentation, 5% complete) — too early to be useful.

So: 33 - 11 + new_features ≤ 80 → new_features ≤ 58
We pick the best ~47 new features from v44's 51 new ones.
"""
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
             'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.',
             'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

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
O2off = 'Oxygen.in.percent.in.off.gas.O2.O2......'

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

        def poly1(col):
            """Linear slope."""
            if col not in group.columns: return 0.0
            v = robust(group[col].values)
            if len(v) < 2: return 0.0
            tt = t[:len(v)]
            if np.std(tt) < 1e-10: return 0.0
            try: return float(np.polyfit(tt, v, 1)[0])
            except: return 0.0

        def poly2(col):
            """Quadratic acceleration."""
            if col not in group.columns: return 0.0
            v = robust(group[col].values)
            if len(v) < 3: return 0.0
            tt = t[:len(v)]
            if np.std(tt) < 1e-10: return 0.0
            try: return float(np.polyfit(tt, v, 2)[0])
            except: return 0.0

        # ── Physics ratios (22 features: NO _5 W5 features) ──
        # We still compute within-window values, but only keep _35, _tr, _nl
        # Exceptions: fb/od get _tr and _nl (most important), others only _35
        
        # Computations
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

        # ── Curated new features (selected from v44 importance) ──
        
        # OUR acceleration (proven important in v44)
        feat['our_ac'] = poly2(OUR)
        
        # AUC for key metabolic variables
        for col_name, short in [(OUR, 'our'), (SF, 'sf'), (CER, 'cer'),
                                 (DO2, 'do'), (RPM, 'rpm'), (Fb, 'fb')]:
            v = robust(group[col_name].values)
            if len(v) > 2:
                tt = t[:len(v)]
                if np.std(tt) > 1e-10:
                    auc = float(np.trapz(v, tt))
                    feat[f'{short}_au'] = auc / (len(v) + 1e-8)

        # DO minimum
        do_arr = robust(group[DO2].values)
        if len(do_arr) > 3:
            feat['do_mn'] = float(np.min(do_arr))
            feat['do_rg'] = float(np.max(do_arr) - np.min(do_arr))
            do_range = np.max(do_arr) - np.min(do_arr)
            if do_range > 1e-8:
                feat['do_re'] = float((do_arr[-1] - np.min(do_arr)) / do_range)

        # OUR temporal asymmetry
        our_arr = robust(group[OUR].values)
        if len(our_arr) > 3:
            ramp = np.linspace(-1, 1, len(our_arr))
            center = np.mean(our_arr)
            feat['our_dp'] = float(np.dot(our_arr - center, ramp)) / len(our_arr)

        # Sugar efficiency
        our_s2 = wmean(OUR); sf_s2 = wmean(SF)
        feat['ose'] = our_s2 / (sf_s2 + 1e-8)
        
        # Off-gas ratio
        o2v = robust(group[O2off].values) if O2off in group.columns else np.array([])
        co2v = robust(group[CO2out].values) if CO2out in group.columns else np.array([])
        if len(o2v) > 0 and len(co2v) > 0:
            ml = min(len(o2v), len(co2v))
            if ml > 0:
                og_ratio = co2v[:ml] / (o2v[:ml] + 1e-8)
                feat['og_r'] = float(np.mean(og_ratio))

        # OUR max
        our_arr2 = robust(group[OUR].values)
        if len(our_arr2) > 0:
            feat['our_mx'] = float(np.max(our_arr2))
        
        # CER slope
        feat['cer_sl'] = poly1(CER)
        
        # Fb slope
        feat['fb_sl'] = poly1(Fb)
        
        # SF max change (keeping, but removing cross-window aggregation of it)
        sf_arr2 = robust(group[SF].values)
        if len(sf_arr2) >= 3:
            diffs = np.diff(sf_arr2)
            if len(diffs) > 0:
                feat['sf_mc'] = float(np.max(np.abs(diffs)))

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

    # No ctrl dummies (proven harmful)

    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')

    final_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    print(f"  v45: {len(final_feat_cols)} features")
    assert len(final_feat_cols) <= 80, f"TOO MANY FEATURES: {len(final_feat_cols)} > 80"
    return features
