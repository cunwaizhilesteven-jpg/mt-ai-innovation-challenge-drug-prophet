# Name: v35_minimal_physics
# Hypothesis: v28 is best at 67 features. Remove everything noisy.
# Focus only on the absolute strongest physics ratios and trends.
# Target: ~35 features max for extreme simplicity on 45 batches.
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

        # Key process vars: only the most important ones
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

        # PHYSICS RATIOS (proven strongest)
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

        # DO trend
        if has_DO:
            do6 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            if len(do6) > 1 and np.std(t[:len(do6)]) > 0:
                feat['do_slope'] = np.polyfit(t[:len(do6)], do6, 1)[0]

        window_features.append(feat)

    df_w = pd.DataFrame(window_features)
    base_names = [c for c in df_w.columns if c not in ['batch_id', 'window_pct']]

    # Aggregate across windows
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
            # Only keep W35 (latest window) and trend
            feat[f'{col}_w35'] = vals[-1]
            if np.std(vals) > 1e-8:
                xp = np.array([5, 10, 20, 35])
                if np.std(xp) > 0 and np.std(vals) > 0:
                    feat[f'{col}_trend'] = np.polyfit(xp, vals, 1)[0]

        results.append(feat)

    features = pd.DataFrame(results).fillna(0.0)
    fc = [c for c in features.columns if c not in ['batch_id']]
    features[fc] = features[fc].replace([np.inf, -np.inf], 0.0).clip(-1e6, 1e6)

    # Control type
    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id', how='left')
    ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=['control_type'])

    # Sample ID
    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')

    final_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    print(f"  v35: {len(final_feat_cols)} features")
    return features
