# Name: v33_phys_ratios
# Hypothesis: Key metabolic ratios (RQ=OUR/CER, CER/Sugar, Heat/Sugar) are missing
# from v28's feature set. CER and Q.kJ features rank outside top 80 individually,
# but their RATIOS with other variables should capture metabolic state.
# Add 3 new physics ratio groups + window trajectory ratios for top features.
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

        # ── Existing Physics Ratios (v28) ──
        has_Fh = 'Heating.water.flow.rate.Fh.L.h.' in group.columns
        has_Fc = 'Heating.cooling.water.flow.rate.Fc.L.h.' in group.columns
        has_DO = 'Dissolved.oxygen.concentration.DO2.mg.L.' in group.columns
        has_T = 'Temperature.T.K.' in group.columns
        has_Fb = 'Base.flow.rate.Fb.L.h.' in group.columns
        has_Fa = 'Acid.flow.rate.Fa.L.h.' in group.columns
        has_RPM = 'Agitator.RPM.RPM.RPM.' in group.columns
        has_OUR = 'Oxygen.Uptake.Rate.OUR..g.min...1...' in group.columns
        has_Fg = 'Aeration.rate.Fg.L.h.' in group.columns
        has_SF = 'Sugar.feed.rate.Fs.L.h.' in group.columns
        has_Oil = 'Oil.flow.Foil.L.hr.' in group.columns

        # Heat flow net
        if has_Fh and has_Fc:
            fh = robust(group['Heating.water.flow.rate.Fh.L.h.'].values)
            fc = robust(group['Heating.cooling.water.flow.rate.Fc.L.h.'].values)
            ml = min(len(fh), len(fc))
            feat['heat_flow_net'] = np.mean(fh[:ml] - fc[:ml]) if ml > 0 else 0.0
        else:
            feat['heat_flow_net'] = 0.0

        # Temperature stability
        if has_T:
            temp = robust(group['Temperature.T.K.'].values)
            feat['temp_stability'] = np.std(temp) / (abs(np.mean(temp)) + 1e-8) if len(temp) > 1 else 0.0
        else:
            feat['temp_stability'] = 0.0

        # Base/acid ratio
        if has_Fb and has_Fa:
            fb = robust(group['Base.flow.rate.Fb.L.h.'].values)
            fa = robust(group['Acid.flow.rate.Fa.L.h.'].values)
            feat['base_acid_ratio'] = np.mean(fb) / (abs(np.mean(fa)) + 1e-8) if len(fb) > 0 and len(fa) > 0 else 0.0
        else:
            feat['base_acid_ratio'] = 0.0

        # DO consumption rate
        if has_DO and len(t) > 1:
            do_v = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            if len(do_v) > 1 and np.std(t[:len(do_v)]) > 0:
                feat['do_consumption_rate'] = abs(np.polyfit(t[:len(do_v)], do_v, 1)[0])
            else:
                feat['do_consumption_rate'] = 0.0
        else:
            feat['do_consumption_rate'] = 0.0

        # RPM per DO
        if has_RPM and has_DO:
            rpm = robust(group['Agitator.RPM.RPM.RPM.'].values)
            do_v2 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(rpm), len(do_v2))
            feat['rpm_per_do'] = np.mean(rpm[:ml]) / (np.mean(do_v2[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['rpm_per_do'] = 0.0

        # OUR per aeration
        if has_OUR and has_Fg:
            our_v = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            fg_v = robust(group['Aeration.rate.Fg.L.h.'].values)
            ml = min(len(our_v), len(fg_v))
            feat['our_per_aeration'] = np.mean(our_v[:ml]) / (np.mean(fg_v[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['our_per_aeration'] = 0.0

        # OUR per DO
        if has_OUR and has_DO:
            our_v2 = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            do_v3 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(our_v2), len(do_v3))
            feat['our_per_do'] = np.mean(our_v2[:ml]) / (np.mean(do_v3[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['our_per_do'] = 0.0

        # Feed/base ratio
        if has_SF and has_Fb:
            sf = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            fb2 = robust(group['Base.flow.rate.Fb.L.h.'].values)
            ml = min(len(sf), len(fb2))
            feat['feed_base_ratio'] = np.mean(sf[:ml]) / (np.mean(fb2[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['feed_base_ratio'] = 0.0

        # Sugar per DO
        if has_SF and has_DO:
            sf2 = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            do_v4 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            ml = min(len(sf2), len(do_v4))
            feat['sugar_per_do'] = np.mean(sf2[:ml]) / (np.mean(do_v4[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['sugar_per_do'] = 0.0

        # Mass balance (existing v28)
        if has_SF:
            sf = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            if len(sf) > 0:
                carbon_in = np.mean(sf) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(sf)
                if has_Oil:
                    oil = robust(group['Oil.flow.Foil.L.hr.'].values)
                    if len(oil) > 0:
                        carbon_in += np.mean(oil) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(oil)
                feat['aa_mass_bal'] = carbon_in * Y_SP
            else:
                feat['aa_mass_bal'] = 0.0
        else:
            feat['aa_mass_bal'] = 0.0

        # ── NEW v33: Metabolic Physics Ratios ──
        has_CER = 'Carbon.evolution.rate.CER.g.h.' in group.columns
        has_Q = 'Generated.heat.Q.kJ.' in group.columns
        has_S = 'Substrate.concentration.S.g.L.' in group.columns

        # 1. RQ = OUR / CER (respiratory quotient — metabolic state indicator)
        if has_OUR and has_CER:
            our_rq = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            cer_rq = robust(group['Carbon.evolution.rate.CER.g.h.'].values)
            ml = min(len(our_rq), len(cer_rq))
            feat['rq_our_cer'] = np.mean(our_rq[:ml]) / (np.mean(cer_rq[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['rq_our_cer'] = 0.0

        # 2. CER per Sugar feed (CO2 yield per carbon input)
        if has_CER and has_SF:
            cer_y = robust(group['Carbon.evolution.rate.CER.g.h.'].values)
            sf_y = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            ml = min(len(cer_y), len(sf_y))
            feat['cer_per_sugar'] = np.mean(cer_y[:ml]) / (np.mean(sf_y[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['cer_per_sugar'] = 0.0

        # 3. Heat per Sugar (metabolic heat yield)
        if has_Q and has_SF:
            q_y = robust(group['Generated.heat.Q.kJ.'].values)
            sf_q = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
            ml = min(len(q_y), len(sf_q))
            feat['heat_per_sugar'] = np.mean(q_y[:ml]) / (np.mean(sf_q[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['heat_per_sugar'] = 0.0

        # 4. DO2 / CER (oxygen per CO2 — complementary to RQ)
        if has_DO and has_CER:
            do_cer = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
            cer_do = robust(group['Carbon.evolution.rate.CER.g.h.'].values)
            ml = min(len(do_cer), len(cer_do))
            feat['do_per_cer'] = np.mean(do_cer[:ml]) / (np.mean(cer_do[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat['do_per_cer'] = 0.0

        # 5. CER * OUR interaction (total metabolic flux)
        if has_CER and has_OUR:
            cer_f = robust(group['Carbon.evolution.rate.CER.g.h.'].values)
            our_f = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
            ml = min(len(cer_f), len(our_f))
            feat['cer_our_product'] = np.mean(cer_f[:ml]) * np.mean(our_f[:ml]) if ml > 0 else 0.0
        else:
            feat['cer_our_product'] = 0.0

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

        # ── NEW v33: Window trajectory ratios for top features ──
        for ratio_col in ['feed_base_ratio', 'our_per_do', 'sugar_per_do', 'rq_our_cer']:
            vals = get_vals(ratio_col)
            # w35 / w5 (late vs early)
            feat[f'{ratio_col}_w35_div_w5'] = vals[3] / (abs(vals[0]) + 1e-6)
            # w35 / w20 (late vs mid)
            feat[f'{ratio_col}_w35_div_w20'] = vals[3] / (abs(vals[2]) + 1e-6)
            # w20 / w5 (mid vs early)
            feat[f'{ratio_col}_w20_div_w5'] = vals[2] / (abs(vals[0]) + 1e-6)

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

    # Feature selection: v10 ranking + priority for new metabolic ratios
    ROOT = Path(__file__).parent.parent
    ranking_path = ROOT / "runs" / "feature_ranking_10fold.json"
    if ranking_path.exists():
        ranking = json.load(open(ranking_path))
        v10_top = ranking.get("top_80", [])
    else:
        v10_top = []

    all_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]

    # Priority: existing ratio features + new metabolic features
    priority_prefixes = [
        'feed_base_ratio', 'our_per_do', 'sugar_per_do',
        'our_per_aeration', 'aa_mass_bal', 'base_acid_ratio',
        # New v33 metabolic ratios
        'rq_our_cer', 'cer_per_sugar', 'heat_per_sugar', 'do_per_cer', 'cer_our_product',
    ]

    selected = []
    for pf in priority_prefixes:
        matches = [c for c in all_feat_cols if c == pf or c.startswith(pf)]
        for m in matches:
            if m not in selected:
                selected.append(m)

    # Fill with v10 ranking up to 70 features
    for feat_name in v10_top:
        if feat_name in all_feat_cols and feat_name not in selected:
            selected.append(feat_name)
        if len(selected) >= 70:
            break

    selected = selected[:70]
    keep = ['sample_id', 'batch_id'] + selected
    features = features[[c for c in keep if c in features.columns]]

    final_feat_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    print(f"  v33: {len(final_feat_cols)} feature columns (target: ~73)")
    return features
