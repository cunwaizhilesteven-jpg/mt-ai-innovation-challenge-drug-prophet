# Name: v32_more_ratios
# Hypothesis: Ratios dominate feature importance. Replace bottom 14 features
# (Time..h., low-importance process means) with new ratio features:
# OUR/Sugar, Aeration/OUR, OUR/RPM, NH3/Base, RPM/Aeration, PAA/Sugar, etc.
# Keep total at 67 features (64 + 3 ctrl).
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

        # Raman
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

        # Extract raw means for ratio computation
        def get_mean(col_name):
            if col_name in group.columns:
                v = robust(group[col_name].values)
                return np.mean(v) if len(v) > 0 else 0.0
            return 0.0

        RPM = get_mean('Agitator.RPM.RPM.RPM.')
        AER = get_mean('Aeration.rate.Fg.L.h.')
        OUR = get_mean('Oxygen.Uptake.Rate.OUR..g.min...1...')
        DO = get_mean('Dissolved.oxygen.concentration.DO2.mg.L.')
        SF = get_mean('Sugar.feed.rate.Fs.L.h.')
        FB = get_mean('Base.flow.rate.Fb.L.h.')
        FA = get_mean('Acid.flow.rate.Fa.L.h.')
        FH = get_mean('Heating.water.flow.rate.Fh.L.h.')
        FC = get_mean('Heating.cooling.water.flow.rate.Fc.L.h.')
        TEMP = get_mean('Temperature.T.K.')
        NH3 = get_mean('NH_3.concentration.off.line.NH3_offline.NH3..g.L...1...')
        PAA = get_mean('PAA.concentration.offline.PAA_offline.PAA..g.L...1...')
        OIL = get_mean('Oil.flow.Foil.L.hr.')
        FW = get_mean('Water.for.injection.dilution.Fw.L.h.')
        WT = get_mean('Vessel.Weight.Wt.Kg.')
        VOL = get_mean('Vessel.Volume.V.L.')
        pH = get_mean('pH.pH.pH.')
        O2out = get_mean('Oxygen.in.percent.in.off.gas.O2.O2......')
        CO2out = get_mean('carbon.dioxide.percent.in.off.gas.CO2outgas...')
        PRESS = get_mean('Air.head.pressure.pressure.bar.')
        DUMP = get_mean('Dumped.broth.flow.Fremoved.L.h.')
        SUB = get_mean('Substrate.concentration.S.g.L.')
        BIO = get_mean('Offline.Biomass.concentratio.X_offline.X.g.L...1...')
        HEAT = get_mean('Generated.heat.Q.kJ.')
        PAA_FLOW = get_mean('PAA.flow.Fpaa.PAA.flow..L.h..')
        FS = SF  # alias

        # Existing ratios
        if FH > 0 or FC > 0:
            feat['heat_flow_net'] = FH - FC
        else:
            feat['heat_flow_net'] = 0.0

        feat['temp_stability'] = np.std(robust(group['Temperature.T.K.'].values)) / (abs(TEMP) + 1e-8) if 'Temperature.T.K.' in group.columns and len(robust(group['Temperature.T.K.'].values)) > 1 else 0.0
        feat['base_acid_ratio'] = FB / (abs(FA) + 1e-8)
        feat['rpm_per_do'] = RPM / (DO + 1e-6)
        feat['our_per_aeration'] = OUR / (AER + 1e-6)
        feat['our_per_do'] = OUR / (DO + 1e-6)
        feat['feed_base_ratio'] = SF / (FB + 1e-6)
        feat['sugar_per_do'] = SF / (DO + 1e-6)
        feat['aa_mass_bal'] = (SF * max(t[-1] - t[0], 0.1) if len(t) > 1 else SF) * Y_SP

        if has_DO := 'Dissolved.oxygen.concentration.DO2.mg.L.' in group.columns:
            do_v = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            feat['do_consumption_rate'] = abs(np.polyfit(t[:len(do_v)], do_v, 1)[0]) if len(do_v) > 1 and len(t) > 1 and np.std(t[:len(do_v)]) > 0 else 0.0
        else:
            feat['do_consumption_rate'] = 0.0

        # NEW ratios
        feat['ratio_our_sugar'] = OUR / (SF + 1e-6)  # Respiration per substrate
        feat['ratio_aeration_our'] = AER / (OUR + 1e-6)  # Aeration efficiency
        feat['ratio_rpm_our'] = RPM / (OUR + 1e-6)  # Mixing per respiration
        feat['ratio_nh3_base'] = NH3 / (FB + 1e-6)  # Nitrogen utilization
        feat['ratio_rpm_aeration'] = RPM / (AER + 1e-6)  # Mixing to aeration
        feat['ratio_sugar_oil'] = SF / (OIL + 1e-6)  # Carbon source ratio
        feat['ratio_fw_wt'] = FW / (WT + 1e-6)  # Dilution rate proxy
        feat['ratio_our_co2'] = OUR / (CO2out + 1e-6)  # Respiratory quotient proxy
        feat['ratio_do_temp'] = DO / (TEMP + 1e-6)  # Oxygen solubility
        feat['ratio_ph_base'] = pH / (FB + 1e-6)  # pH regulation efficiency
        feat['ratio_paa_sugar'] = PAA / (SF + 1e-6)  # PAA to substrate
        feat['ratio_bio_sugar'] = BIO / (SF + 1e-6)  # Biomass yield proxy
        feat['ratio_heat_rpm'] = HEAT / (RPM + 1e-6)  # Heat per mixing
        feat['ratio_dump_sugar'] = DUMP / (SF + 1e-6)  # Broth removal ratio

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

        for col in base_names:
            vals = get_vals(col)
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

    # Feature selection: all ratios + v10 top features, total 64
    ROOT = Path(__file__).parent.parent
    ranking_path = ROOT / "runs" / "feature_ranking_10fold.json"
    if ranking_path.exists():
        ranking = json.load(open(ranking_path))
        v10_top = ranking.get("top_80", [])
    else:
        v10_top = []

    all_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]

    # Priority: ALL ratio features (existing + new)
    ratio_bases = [
        'feed_base_ratio', 'our_per_do', 'sugar_per_do', 'our_per_aeration',
        'base_acid_ratio', 'rpm_per_do', 'aa_mass_bal', 'heat_flow_net',
        'temp_stability', 'do_consumption_rate',
        'ratio_our_sugar', 'ratio_aeration_our', 'ratio_rpm_our', 'ratio_nh3_base',
        'ratio_rpm_aeration', 'ratio_sugar_oil', 'ratio_fw_wt', 'ratio_our_co2',
        'ratio_do_temp', 'ratio_ph_base', 'ratio_paa_sugar', 'ratio_bio_sugar',
        'ratio_heat_rpm', 'ratio_dump_sugar',
    ]

    selected = []
    for base in ratio_bases:
        matches = [c for c in all_feat_cols if c.startswith(base) and c not in selected]
        # Take top variants: w35 first, then trend, then w20
        priority_variants = ['_w35', '_trend', '_w20', '_max_change', '_w10', '_w5', '_early_late_diff']
        for variant in priority_variants:
            for m in matches:
                if m.endswith(variant) and m not in selected:
                    selected.append(m)
                    break

    # Fill remaining from v10
    for feat_name in v10_top:
        if feat_name in all_feat_cols and feat_name not in selected:
            selected.append(feat_name)
        if len(selected) >= 64:
            break

    selected = selected[:64]
    keep = ['sample_id', 'batch_id'] + selected
    features = features[[c for c in keep if c in features.columns]]

    final_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    print(f"  v32: {len(final_cols)} feature columns")
    return features
