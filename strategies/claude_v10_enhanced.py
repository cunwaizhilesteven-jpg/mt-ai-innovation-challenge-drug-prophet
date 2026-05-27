"""
v10_enhanced: v10's framework + physics ratios + better time series engineering.

v10's 80 features use: raw process variable window stats + offline vars + Raman + DO consumption.
v40's 33 features use: physics ratios + time-weighted avg + cross-window trend.

Key insight from ablation:
- Physics ratios (fb, od, sd, etc) are the MOST important features — critical to keep
- v10's unique contributions: offline vars (NH3, X, S, PAA), Raman, DO consumption rate, Time..h
- v10 process variable window stats → redundant with physics ratios

This version:
1. v40's physics ratios (fb, od, sd, oa, rq, rd, ba, hn, ts, ci, ds) with time-weighted avg + W35 + trend + nl
2. v10's offline variables (NH3, X, S, PAA) at W35 + trend
3. v10's Raman features (slope, curvature, energy) + trend
4. v10's DO consumption rate
5. v10's Time..h (time-on-task progression)
6. v10's temperature stability
Target: ~55 features (between v10's 80 and v40's 33)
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

        # ── Column aliases ──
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
        NH3_shots = 'Ammonia.shots.NH3_shots.kgs.'
        O2off = 'Oxygen.in.percent.in.off.gas.O2.O2......'
        pH = 'pH.pH.pH.'

        # ── 1. Physics ratios (v40) ──
        feat['fb'] = wmean(SF) / (wmean(Fb) + 1e-8)
        feat['od'] = wmean(OUR) / (wmean(DO2) + 1e-8)
        feat['sd'] = wmean(SF) / (wmean(DO2) + 1e-8)
        feat['oa'] = wmean(OUR) / (wmean(Fg) + 1e-8)
        feat['rq'] = wmean(CO2) / (wmean(OUR) + 1e-8)
        feat['rd'] = wmean(RPM) / (wmean(DO2) + 1e-8)
        feat['ba'] = wmean(Fb) / (abs(wmean(Fa)) + 1e-8)
        feat['hn'] = wmean(Fh) - wmean(Fc)
        ts_std = robust(group[T].values)
        feat['ts'] = np.std(ts_std) if len(ts_std) > 1 else 0.0
        cs = wmean(SF); co = wmean(Oil)
        feat['ci'] = cs + 0.5 * co
        
        do_arr = robust(group[DO2].values)
        if len(do_arr) > 1 and np.std(t[:len(do_arr)]) > 1e-10:
            feat['ds'] = np.polyfit(t[:len(do_arr)], do_arr, 1)[0]
        else:
            feat['ds'] = 0.0

        # ── 2. Offline variables ──
        for col_name, short_name in [(NH3_off, 'nh3'), (X_off, 'x'), (S_off, 's'), (PAA_off, 'paa')]:
            if col_name in group.columns:
                v = robust(group[col_name].values)
                if len(v) > 0:
                    feat[f'{short_name}'] = float(np.mean(v))

        # ── 3. DO consumption rate ──
        do_v = robust(group[DO2].values)
        if len(do_v) > 2 and np.std(t[:len(do_v)]) > 1e-10:
            yield_t = t[:len(do_v)]
            feat['do_cons'] = abs(np.polyfit(yield_t, do_v, 1)[0])
        else:
            feat['do_cons'] = 0.0

        # ── 4. Raman features ──
        raman_cols = sorted([c for c in group.columns if c.startswith('spc_') and c in group.columns])
        if len(raman_cols) >= 3:
            raman_arr = np.array([wmean(c) for c in raman_cols])
            xr = np.arange(len(raman_arr))
            if np.std(raman_arr) > 1e-8 and np.std(xr) > 0:
                ram_slope = np.polyfit(xr, raman_arr, 1)[0]
                feat['ram_sl'] = ram_slope
                feat['ram_curv'] = 2 * raman_arr[2] - raman_arr[1] - raman_arr[0]
            feat['ram_en'] = float(np.sum(raman_arr ** 2))

        # ── 5. Time features ──
        if 'Time..h.' in group.columns:
            t_time = robust(group['Time..h.'].values)
            if len(t_time) > 0:
                feat['time_w'] = float(np.mean(t_time))
                if len(t_time) > 1:
                    feat['time_slope'] = float(np.polyfit(np.arange(len(t_time)), t_time, 1)[0])

        # ── 6. OUR max change ──
        our_arr = robust(group[OUR].values)
        if len(our_arr) >= 3:
            diffs = np.diff(our_arr)
            if len(diffs) > 0:
                feat['our_mc'] = float(np.max(np.abs(diffs)))

        # ── 7. Temperature stability ──
        temp_arr = robust(group[T].values)
        if len(temp_arr) >= 3:
            diffs_t = np.diff(temp_arr)
            if len(diffs_t) > 0:
                feat['temp_mc'] = float(np.max(np.abs(diffs_t)))
        
        # ── 8. pH at W35 ──
        pHv = robust(group[pH].values)
        if len(pHv) > 0:
            feat['ph'] = float(np.mean(pHv))
        
        # ── 9. O2 in off-gas ──
        o2v = robust(group[O2off].values)
        if len(o2v) > 0:
            feat['o2off'] = float(np.mean(o2v))
        
        # ── 10. NH3 shots (nutrient addition) ──
        nh3sh = robust(group[NH3_shots].values)
        if len(nh3sh) > 0:
            feat['nh3shots'] = float(np.mean(nh3sh))
        
        # ── 11. DO minimum (oxygen trough) ──
        do_v2 = robust(group[DO2].values)
        if len(do_v2) > 0:
            feat['do_min'] = float(np.min(do_v2))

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
            feat[f'{col}_5'] = vals[0]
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
    print(f"  v10_enhanced: {len(final_feat_cols)} features")
    return features
