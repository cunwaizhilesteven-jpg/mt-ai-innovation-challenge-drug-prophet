"""
v37_v35_plus: Build on v35's 23 feature base.
Add: Raman-derived features (SNV-encoded spectral moments), 
     and DO/OUR/CO2 rate-of-change features.
Target: ~35 features
"""
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
             'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.',
             'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def robust(arr):
    a = arr.astype(float)
    a = a[~np.isnan(a) & ~np.isinf(a)]
    return a

def extract_features(df):
    process_cols = [c for c in df.columns if c not in SKIP + LEAKAGE + REFERENCE and not c.startswith('spc_')]
    process_cols = [c for c in process_cols if c not in LEAKAGE and c not in REFERENCE]
    raman_cols = [c for c in df.columns if c.startswith('spc_')]

    grouped = df.groupby(['batch_id', 'window_pct'])
    window_features = []

    for (batch, window), group in grouped:
        feat = {'batch_id': batch, 'window_pct': window}
        t = group['t_rel'].values if 't_rel' in group.columns else np.arange(len(group))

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

        # ── V35 physics ratios (identical logic) ──
        if has_SF and has_Fb:
            sf = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            fb = robust(group['Base.flow.rate.Fb.L.h.'].values)
            feat['feed_base'] = np.mean(sf) / (np.mean(fb) + 1e-8)
        if has_OUR and has_DO:
            our = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            do_v = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            feat['our_per_do'] = np.mean(our) / (np.mean(do_v) + 1e-8)
        if has_SF and has_DO:
            sf2 = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            do2 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            feat['sugar_per_do'] = np.mean(sf2) / (np.mean(do2) + 1e-8)
        if has_OUR and has_Fg:
            our3 = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            fg = robust(group['Aeration.rate.Fg.L.h.'].values)
            feat['our_per_aer'] = np.mean(our3) / (np.mean(fg) + 1e-8)
        if has_CO2 and has_OUR:
            cer = robust(group['CO2..production.rate.CERT.g.min...1...'].values)
            our4 = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            feat['rq'] = np.mean(cer) / (np.mean(our4) + 1e-8)
        if has_RPM and has_DO:
            rpm = robust(group['Agitator.RPM.RPM.RPM.'].values)
            do5 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            feat['rpm_per_do'] = np.mean(rpm) / (np.mean(do5) + 1e-8)
        if has_Fb and has_Fa:
            fb2 = robust(group['Base.flow.rate.Fb.L.h.'].values)
            fa = robust(group['Acid.flow.rate.Fa.L.h.'].values)
            feat['base_acid'] = np.mean(fb2) / (abs(np.mean(fa)) + 1e-8)
        if has_Fh and has_Fc:
            fh = robust(group['Heating.water.flow.rate.Fh.L.h.'].values)
            fc = robust(group['Heating.cooling.water.flow.rate.Fc.L.h.'].values)
            ml = min(len(fh), len(fc))
            feat['heat_net'] = np.mean(fh[:ml] - fc[:ml]) if ml > 0 else 0.0
        if has_T:
            temp = robust(group['Temperature.T.K.'].values)
            feat['temp_std'] = np.std(temp) if len(temp) > 1 else 0.0
        if has_SF and has_Oil:
            sf3 = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            oil = robust(group['Oil.flow.Foil.L.hr.'].values)
            ml = min(len(sf3), len(oil))
            feat['carbon_in'] = np.mean(sf3[:ml]) + np.mean(oil[:ml]) * 0.5
        if has_DO:
            do6 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            if len(do6) > 1 and np.std(t[:len(do6)]) > 0:
                feat['do_slope'] = np.polyfit(t[:len(do6)], do6, 1)[0]

        # ── NEW: Raman spectral features ──
        if raman_cols:
            spec = []
            for col in raman_cols:
                if col in group.columns:
                    v = robust(group[col].values)
                    spec.append(np.mean(v) if len(v) > 0 else 0.0)
            if spec:
                spec = np.array(spec)
                # SNV normalization
                mu, std = np.mean(spec), np.std(spec)
                if std > 1e-8:
                    snv = (spec - mu) / std
                else:
                    snv = spec * 0.0
                
                # Spectral moments (statistics of the SNV spectrum)
                x = np.arange(len(snv))
                feat['ram_sp_mean'] = np.mean(snv)
                feat['ram_sp_std'] = np.std(snv)
                # Spectral skew (asymmetry indicator)
                if np.std(snv) > 1e-8:
                    feat['ram_sp_skew'] = np.mean(((snv - np.mean(snv)) / np.std(snv)) ** 3)
                else:
                    feat['ram_sp_skew'] = 0.0
                # Energy concentrated in first vs second half
                mid = len(snv) // 2
                e1 = np.sum(snv[:mid]**2) / (mid + 1)
                e2 = np.sum(snv[mid:]**2) / (len(snv) - mid + 1e-8)
                feat['ram_energy_ratio'] = e1 / (e2 + 1e-8) if e2 > 0 else 0.0
        
        # ── NEW: Rate of change features ──
        # DO rate of change captures metabolic activity intensity
        if has_DO and len(t) > 2:
            do7 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            if len(do7) > 3:
                # Total variation (roughness) of DO signal
                feat['do_tv'] = np.sum(np.abs(np.diff(do7))) / (len(do7) - 1)
        
        if has_OUR and len(t) > 2:
            our5 = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            if len(our5) > 3:
                feat['our_tv'] = np.sum(np.abs(np.diff(our5))) / (len(our5) - 1)
                # OUR max-to-mean ratio
                feat['our_peak'] = np.max(our5) / (np.mean(our5) + 1e-8)
        
        if has_CO2 and len(t) > 2:
            cer2 = robust(group['CO2..production.rate.CERT.g.min...1...'].values)
            if len(cer2) > 3:
                feat['cer_tv'] = np.sum(np.abs(np.diff(cer2))) / (len(cer2) - 1)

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
            feat[f'{col}_w35'] = vals[-1]
            if np.std(vals) > 1e-8:
                xp = np.array([5, 10, 20, 35])
                if np.std(xp) > 0 and np.std(vals) > 0:
                    feat[f'{col}_tr'] = np.polyfit(xp, vals, 1)[0]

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
    print(f"  v37: {len(final_feat_cols)} features")
    return features
