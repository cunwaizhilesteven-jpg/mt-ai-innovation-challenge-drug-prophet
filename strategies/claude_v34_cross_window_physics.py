# Name: v34_cross_window_physics
# Hypothesis: Cross-window interactions of physical ratios capture fermentation phase transitions
# better than single-window features. Limited to ~75 features to avoid overfitting on 45 batches.
import pandas as pd
import numpy as np
import json
from pathlib import Path

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
             'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.',
             'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']
Y_SP = 0.9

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

        for col in process_cols:
            if col in group.columns:
                v = robust(group[col].values)
                feat[f'{col}__mean'] = np.mean(v) if len(v) > 0 else 0.0

        raman_vals = []
        for col in raman_cols:
            if col in group.columns:
                v = robust(group[col].values)
                mv = np.mean(v) if len(v) > 0 else 0.0
                feat[f'{col}__mean'] = mv
                raman_vals.append(mv)

        if len(raman_vals) > 0:
            raman_arr = np.array(raman_vals)
            x = np.arange(len(raman_arr))
            if np.std(x) > 0 and np.std(raman_arr) > 0:
                feat['raman_slope'] = np.polyfit(x, raman_arr, 1)[0]
            else:
                feat['raman_slope'] = 0.0
            if len(raman_arr) >= 2 and raman_arr[1] != 0:
                feat['raman_pc1_pc2_ratio'] = raman_arr[0] / abs(raman_arr[1])
            else:
                feat['raman_pc1_pc2_ratio'] = 0.0
            if len(raman_arr) >= 3:
                feat['raman_curvature'] = raman_arr[2] - 2*raman_arr[1] + raman_arr[0]
            else:
                feat['raman_curvature'] = 0.0
            feat['raman_energy'] = np.sum(raman_arr**2)
            raman_snv = (raman_arr - np.mean(raman_arr)) / (np.std(raman_arr) + 1e-8)
            if np.std(x) > 0:
                feat['aa_r_snv_slope'] = np.polyfit(x, raman_snv, 1)[0]
            else:
                feat['aa_r_snv_slope'] = 0.0
            if len(raman_snv) >= 3:
                feat['aa_r_snv_curve'] = raman_snv[2] - 2*raman_snv[1] + raman_snv[0]
            else:
                feat['aa_r_snv_curve'] = 0.0
            feat['aa_r_snv_energy'] = np.sum(raman_snv**2)

        # Physics ratios (per window)
        has_Fh = 'Heating.water.flow.rate.Fh.L.h.' in group.columns
        has_Fc = 'Heating.cooling.water.flow.rate.Fc.L.h.' in group.columns
        has_T = 'Temperature.T.K.' in group.columns
        has_DO = 'Dissolved.oxygen.concentration.DO2.mg.L.' in group.columns
        has_Fb = 'Base.flow.rate.Fb.L.h.' in group.columns
        has_Fa = 'Acid.flow.rate.Fa.L.h.' in group.columns
        has_OUR = 'Oxygen.Uptake.Rate.OUR..g.min...1...' in group.columns
        has_Fg = 'Aeration.rate.Fg.L.h.' in group.columns
        has_SF = 'Sugar.feed.rate.Fs.L.h.' in group.columns
        has_RPM = 'Agitator.RPM.RPM.RPM.' in group.columns
        has_Oil = 'Oil.flow.Foil.L.hr.' in group.columns
        has_CO2 = 'CO2..production.rate.CERT.g.min...1...' in group.columns

        if has_SF and has_Fb:
            sf = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            fb = robust(group['Base.flow.rate.Fb.L.h.'].values)
            ml = min(len(sf), len(fb))
            feat['feed_base_ratio'] = np.mean(sf[:ml]) / (np.mean(fb[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['feed_base_ratio'] = 0.0

        if has_OUR and has_DO:
            our = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            do_v = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(our), len(do_v))
            feat['our_per_do'] = np.mean(our[:ml]) / (np.mean(do_v[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['our_per_do'] = 0.0

        if has_SF and has_DO:
            sf2 = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            do2 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(sf2), len(do2))
            feat['sugar_per_do'] = np.mean(sf2[:ml]) / (np.mean(do2[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['sugar_per_do'] = 0.0

        if has_OUR and has_Fg:
            our3 = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            fg = robust(group['Aeration.rate.Fg.L.h.'].values)
            ml = min(len(our3), len(fg))
            feat['our_per_aeration'] = np.mean(our3[:ml]) / (np.mean(fg[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['our_per_aeration'] = 0.0

        if has_CO2 and has_OUR:
            cer = robust(group['CO2..production.rate.CERT.g.min...1...'].values)
            our4 = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            ml = min(len(cer), len(our4))
            rq = np.mean(cer[:ml]) / (np.mean(our4[:ml]) + 1e-6) if ml > 0 else 0.0
            feat['resp_quotient'] = rq
        else:
            feat['resp_quotient'] = 0.0

        if has_Fh and has_Fc:
            fh = robust(group['Heating.water.flow.rate.Fh.L.h.'].values)
            fc = robust(group['Heating.cooling.water.flow.rate.Fc.L.h.'].values)
            ml = min(len(fh), len(fc))
            feat['heat_flow_net'] = np.mean(fh[:ml] - fc[:ml]) if ml > 0 else 0.0
        else:
            feat['heat_flow_net'] = 0.0

        if has_T:
            temp = robust(group['Temperature.T.K.'].values)
            feat['temp_stability'] = np.std(temp) / (abs(np.mean(temp)) + 1e-8) if len(temp) > 1 else 0.0
        else:
            feat['temp_stability'] = 0.0

        if has_Fb and has_Fa:
            fb2 = robust(group['Base.flow.rate.Fb.L.h.'].values)
            fa = robust(group['Acid.flow.rate.Fa.L.h.'].values)
            feat['base_acid_ratio'] = np.mean(fb2) / (abs(np.mean(fa)) + 1e-8) if len(fb2) > 0 and len(fa) > 0 else 0.0
        else:
            feat['base_acid_ratio'] = 0.0

        if has_RPM and has_DO:
            rpm = robust(group['Agitator.RPM.RPM.RPM.'].values)
            do5 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(rpm), len(do5))
            feat['rpm_per_do'] = np.mean(rpm[:ml]) / (np.mean(do5[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['rpm_per_do'] = 0.0

        if has_SF:
            sf3 = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            if len(sf3) > 0:
                carbon_in = np.mean(sf3) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(sf3)
                if has_Oil:
                    oil = robust(group['Oil.flow.Foil.L.hr.'].values)
                    if len(oil) > 0:
                        carbon_in += np.mean(oil) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(oil)
                feat['aa_mass_bal'] = carbon_in * Y_SP
            else:
                feat['aa_mass_bal'] = 0.0
        else:
            feat['aa_mass_bal'] = 0.0

        if has_DO and len(t) > 1:
            do6 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            if len(do6) > 1 and np.std(t[:len(do6)]) > 0:
                feat['do_consumption_rate'] = abs(np.polyfit(t[:len(do6)], do6, 1)[0])
            else:
                feat['do_consumption_rate'] = 0.0
        else:
            feat['do_consumption_rate'] = 0.0

        window_features.append(feat)

    df_w = pd.DataFrame(window_features)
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

        windows_vals = {}
        for col in base_names:
            vals = get_vals(col)
            windows_vals[col] = vals
            for i, w in enumerate([5, 10, 20, 35]):
                feat[f'{col}_w{w}'] = vals[i]

            if np.std(vals) > 1e-8:
                x = np.array([5, 10, 20, 35])
                if np.std(x) > 0 and np.std(vals) > 0:
                    feat[f'{col}_trend'] = np.polyfit(x, vals, 1)[0]
                else:
                    feat[f'{col}_trend'] = 0.0
                feat[f'{col}_max_change'] = np.max(np.abs(np.diff(vals))) if len(vals) > 1 else 0.0
                feat[f'{col}_early_late_diff'] = vals[-1] - vals[0]
            else:
                feat[f'{col}_trend'] = 0.0
                feat[f'{col}_max_change'] = 0.0
                feat[f'{col}_early_late_diff'] = 0.0

        # Cross-window interaction features
        if 'our_per_do' in windows_vals and 'feed_base_ratio' in windows_vals:
            our_do_w = windows_vals['our_per_do']
            feed_base_w = windows_vals['feed_base_ratio']
            feat['our_do_feed_base_prod'] = np.mean(our_do_w * feed_base_w)
            feat['our_do_feed_base_late_diff'] = our_do_w[-1] - feed_base_w[-1]
            feat['our_do_feed_base_ratio_change'] = (our_do_w[-1]/(feed_base_w[-1]+1e-6)) - (our_do_w[0]/(feed_base_w[0]+1e-6))

        if 'sugar_per_do' in windows_vals and 'our_per_do' in windows_vals:
            sugar_do_w = windows_vals['sugar_per_do']
            our_do_w = windows_vals['our_per_do']
            feat['sugar_our_coupling'] = np.mean(np.abs(sugar_do_w - our_do_w))
            feat['sugar_our_coupling_trend'] = (sugar_do_w[-1]-our_do_w[-1]) - (sugar_do_w[0]-our_do_w[0])

        if 'resp_quotient' in windows_vals and 'do_consumption_rate' in windows_vals:
            rq_w = windows_vals['resp_quotient']
            do_cons_w = windows_vals['do_consumption_rate']
            feat['rq_do_coupling'] = np.mean(rq_w * do_cons_w)

        if 'heat_flow_net' in windows_vals and 'rpm_per_do' in windows_vals:
            heat_w = windows_vals['heat_flow_net']
            rpm_w = windows_vals['rpm_per_do']
            feat['heat_rpm_coupling'] = np.mean(heat_w * rpm_w)

        if 'our_per_aeration' in windows_vals and 'base_acid_ratio' in windows_vals:
            oa_w = windows_vals['our_per_aeration']
            ba_w = windows_vals['base_acid_ratio']
            feat['oa_ba_coupling'] = np.mean(oa_w * ba_w)

        if 'aa_mass_bal' in windows_vals and 'feed_base_ratio' in windows_vals:
            mb_w = windows_vals['aa_mass_bal']
            fb_w = windows_vals['feed_base_ratio']
            feat['mb_fb_coupling'] = np.mean(mb_w * fb_w)

        if 'our_per_do' in windows_vals and 'sugar_per_do' in windows_vals:
            our_w = windows_vals['our_per_do']
            sug_w = windows_vals['sugar_per_do']
            mid_our_grad = (our_w[2] - our_w[0]) / 15.0 if our_w[2] != our_w[0] else 0
            late_our_grad = (our_w[3] - our_w[2]) / 15.0
            mid_sug_grad = (sug_w[2] - sug_w[0]) / 15.0 if sug_w[2] != sug_w[0] else 0
            late_sug_grad = (sug_w[3] - sug_w[2]) / 15.0
            feat['our_grad_change'] = late_our_grad - mid_our_grad
            feat['sug_grad_change'] = late_sug_grad - mid_sug_grad

        if 'raman_curvature' in windows_vals and 'aa_mass_bal' in windows_vals:
            rc_w = windows_vals['raman_curvature']
            mb_w = windows_vals['aa_mass_bal']
            feat['raman_mass_coupling'] = np.mean(rc_w * mb_w)

        results.append(feat)

    features = pd.DataFrame(results)
    fc = [c for c in features.columns if c not in ['batch_id']]
    features[fc] = features[fc].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e6, 1e6)

    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id', how='left')
    ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=['control_type'])

    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')

    all_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]

    priority = [
        'feed_base_ratio_w35', 'feed_base_ratio_w20', 'feed_base_ratio_trend',
        'our_per_do_w35', 'our_per_do_w20', 'our_per_do_trend',
        'sugar_per_do_w35', 'sugar_per_do_trend',
        'our_per_aeration_w35', 'our_per_aeration_trend',
        'aa_mass_bal_w35', 'aa_mass_bal_trend',
        'base_acid_ratio_w35', 'base_acid_ratio_trend',
        'rpm_per_do_w35', 'do_consumption_rate_w35',
        'heat_flow_net_w35', 'temp_stability_w35',
        'resp_quotient_w35', 'resp_quotient_trend',
        'our_do_feed_base_prod', 'our_do_feed_base_late_diff',
        'sugar_our_coupling', 'sugar_our_coupling_trend',
        'rq_do_coupling', 'heat_rpm_coupling',
        'oa_ba_coupling', 'mb_fb_coupling',
        'our_grad_change', 'sug_grad_change',
        'raman_mass_coupling',
    ]

    selected = []
    for pf in priority:
        matches = [c for c in all_feat_cols if c == pf or c.startswith(pf)]
        for m in matches:
            if m not in selected:
                selected.append(m)

    remaining = [c for c in all_feat_cols if c not in selected]
    if remaining:
        variances = features[remaining].var()
        remaining_sorted = variances.sort_values(ascending=False).index.tolist()
        for c in remaining_sorted:
            if len(selected) >= 72:
                break
            selected.append(c)

    selected = selected[:72]
    keep = ['sample_id', 'batch_id'] + selected
    features = features[[c for c in keep if c in features.columns]]

    final_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    print(f"  v34: {len(final_feat_cols)} feature columns (target: 72+3 ctrl)")
    return features
