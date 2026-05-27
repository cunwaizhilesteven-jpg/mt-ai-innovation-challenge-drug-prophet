# Name: v13_rfe10_fine
# Hypothesis: Recursive Feature Elimination (9 rounds, 248→80) finds a
# less redundant feature set than single-shot importance ranking.
# RFE re-fits after each elimination, revealing features that are
# conditionally important rather than marginally important.
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
             'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.',
             'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

# Top 80 from 9-round RFE (248→228→208→188→168→148→128→108→88→80)
FINE_RFE_TOP80 = [
    "Carbon.evolution.rate.CER.g.h.__mean_w5",
    "Ammonia.shots.NH3_shots.kgs.__mean_w10",
    "pH.pH.pH.__mean_w20",
    "Water.for.injection.dilution.Fw.L.h.__mean_w5",
    "Dumped.broth.flow.Fremoved.L.h.__mean_early_late_diff",
    "Agitator.RPM.RPM.RPM.__mean_max_change",
    "heat_flow_net_w5",
    "Sugar.feed.rate.Fs.L.h.__mean_w20",
    "Acid.flow.rate.Fa.L.h.__mean_max_change",
    "Base.flow.rate.Fb.L.h.__mean_early_late_diff",
    "Heating.water.flow.rate.Fh.L.h.__mean_trend",
    "PAA.concentration.offline.PAA_offline.PAA..g.L...1...__mean_max_change",
    "Air.head.pressure.pressure.bar.__mean_max_change",
    "heat_flow_net_w10",
    "Viscosity.Viscosity_offline.centPoise.__mean_w10",
    "raman_slope_max_change",
    "Vessel.Volume.V.L.__mean_w5",
    "Base.flow.rate.Fb.L.h.__mean_max_change",
    "Dumped.broth.flow.Fremoved.L.h.__mean_max_change",
    "PAA.concentration.offline.PAA_offline.PAA..g.L...1...__mean_w10",
    "pH.pH.pH.__mean_w35",
    "Sugar.feed.rate.Fs.L.h.__mean_max_change",
    "Ammonia.shots.NH3_shots.kgs.__mean_w35",
    "Heating.cooling.water.flow.rate.Fc.L.h.__mean_max_change",
    "Acid.flow.rate.Fa.L.h.__mean_w20",
    "Dissolved.oxygen.concentration.DO2.mg.L.__mean_w5",
    "Oxygen.in.percent.in.off.gas.O2.O2......__mean_w10",
    "heat_flow_net_trend",
    "Temperature.T.K.__mean_w10",
    "Base.flow.rate.Fb.L.h.__mean_trend",
    "Oxygen.Uptake.Rate.OUR..g.min...1...__mean_w20",
    "Dumped.broth.flow.Fremoved.L.h.__mean_w35",
    "Dumped.broth.flow.Fremoved.L.h.__mean_w5",
    "NH_3.concentration.off.line.NH3_offline.NH3..g.L...1...__mean_w5",
    "temp_stability_w10",
    "Viscosity.Viscosity_offline.centPoise.__mean_w20",
    "Temperature.T.K.__mean_trend",
    "Oil.flow.Foil.L.hr.__mean_w10",
    "Aeration.rate.Fg.L.h.__mean_trend",
    "do_consumption_rate_w20",
    "Heating.water.flow.rate.Fh.L.h.__mean_w20",
    "Ammonia.shots.NH3_shots.kgs.__mean_w20",
    "Vessel.Volume.V.L.__mean_w20",
    "Generated.heat.Q.kJ.__mean_w20",
    "Oil.flow.Foil.L.hr.__mean_w5",
    "PAA.concentration.offline.PAA_offline.PAA..g.L...1...__mean_w20",
    "do_consumption_rate_w35",
    "Aeration.rate.Fg.L.h.__mean_w20",
    "Offline.Biomass.concentratio.X_offline.X.g.L...1...__mean_w10",
    "raman_curvature_trend",
    "NH_3.concentration.off.line.NH3_offline.NH3..g.L...1...__mean_w10",
    "Substrate.concentration.S.g.L.__mean_early_late_diff",
    "Water.for.injection.dilution.Fw.L.h.__mean_max_change",
    "NH_3.concentration.off.line.NH3_offline.NH3..g.L...1...__mean_early_late_diff",
    "Oxygen.in.percent.in.off.gas.O2.O2......__mean_max_change",
    "raman_slope_w5",
    "Oxygen.Uptake.Rate.OUR..g.min...1...__mean_trend",
    "Agitator.RPM.RPM.RPM.__mean_w20",
    "do_consumption_rate_w10",
    "Agitator.RPM.RPM.RPM.__mean_w35",
    "Water.for.injection.dilution.Fw.L.h.__mean_w10",
    "Oxygen.Uptake.Rate.OUR..g.min...1...__mean_w35",
    "temp_stability_w5",
    "Dissolved.oxygen.concentration.DO2.mg.L.__mean_w20",
    "PAA.concentration.offline.PAA_offline.PAA..g.L...1...__mean_w35",
    "Viscosity.Viscosity_offline.centPoise.__mean_max_change",
    "Oxygen.Uptake.Rate.OUR..g.min...1...__mean_max_change",
    "Oil.flow.Foil.L.hr.__mean_max_change",
    "Dissolved.oxygen.concentration.DO2.mg.L.__mean_max_change",
    "Dumped.broth.flow.Fremoved.L.h.__mean_w20",
    "Ammonia.shots.NH3_shots.kgs.__mean_early_late_diff",
    "Heating.water.flow.rate.Fh.L.h.__mean_max_change",
    "Offline.Biomass.concentratio.X_offline.X.g.L...1...__mean_max_change",
    "Oxygen.Uptake.Rate.OUR..g.min...1...__mean_early_late_diff",
    "pH.pH.pH.__mean_trend",
    "PAA.concentration.offline.PAA_offline.PAA..g.L...1...__mean_w5",
    "Oxygen.in.percent.in.off.gas.O2.O2......__mean_early_late_diff",
    "Base.flow.rate.Fb.L.h.__mean_w35",
    "Heating.cooling.water.flow.rate.Fc.L.h.__mean_w10",
    "raman_slope_trend",
]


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
                raman_vals.append(np.mean(v) if len(v) > 0 else 0.0)
        if len(raman_vals) > 0:
            raman_arr = np.array(raman_vals)
            x = np.arange(len(raman_arr))
            if np.std(x) > 0 and np.std(raman_arr) > 0:
                feat['raman_slope'] = np.polyfit(x, raman_arr, 1)[0]
            else:
                feat['raman_slope'] = 0.0
            if len(raman_arr) >= 3:
                feat['raman_curvature'] = raman_arr[2] - 2 * raman_arr[1] + raman_arr[0]
            else:
                feat['raman_curvature'] = 0.0
            feat['raman_energy'] = np.sum(raman_arr ** 2)

        has_Fh = 'Heating.water.flow.rate.Fh.L.h.' in group.columns
        has_Fc = 'Heating.cooling.water.flow.rate.Fc.L.h.' in group.columns
        has_DO = 'Dissolved.oxygen.concentration.DO2.mg.L.' in group.columns
        has_T = 'Temperature.T.K.' in group.columns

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

        if has_DO and len(t) > 1:
            do_v = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            if len(do_v) > 1 and np.std(t[:len(do_v)]) > 0:
                feat['do_consumption_rate'] = abs(np.polyfit(t[:len(do_v)], do_v, 1)[0])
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

        for col in base_names:
            vals = []
            for w in [5, 10, 20, 35]:
                wd = bd[bd['window_pct'] == w]
                if len(wd) > 0:
                    v = wd[col].values[0]
                    vals.append(v if not (np.isnan(v) or np.isinf(v)) else 0.0)
                else:
                    vals.append(0.0)
            vals_arr = np.array(vals)

            for i, w in enumerate([5, 10, 20, 35]):
                feat[f'{col}_w{w}'] = vals_arr[i]

            if np.std(vals_arr) > 1e-8:
                x = np.array([5, 10, 20, 35])
                if np.std(x) > 0 and np.std(vals_arr) > 0:
                    feat[f'{col}_trend'] = np.polyfit(x, vals_arr, 1)[0]
                else:
                    feat[f'{col}_trend'] = 0.0
                feat[f'{col}_max_change'] = np.max(np.abs(np.diff(vals_arr))) if len(vals_arr) > 1 else 0.0
                feat[f'{col}_early_late_diff'] = vals_arr[-1] - vals_arr[0]
            else:
                feat[f'{col}_trend'] = 0.0
                feat[f'{col}_max_change'] = 0.0
                feat[f'{col}_early_late_diff'] = 0.0

        results.append(feat)

    features = pd.DataFrame(results)

    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id', how='left')
    ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=['control_type'])

    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')

    fc = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    features[fc] = features[fc].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e6, 1e6)

    keep = ['sample_id', 'batch_id'] + [c for c in FINE_RFE_TOP80 if c in features.columns]
    features = features[keep]

    return features
