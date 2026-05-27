# Name: v23_evolved
# Hypothesis: Genetic algorithm evolved feature set.
# 83 features, CV MAE = 4.2378
# 11 gens, 280 evals
import pandas as pd
import numpy as np

SKIP = ["sample_id", "batch_id", "control_type", "control_type_id", "window_pct", "step_idx", "t_rel"]
LEAKAGE = ["Offline.Penicillin.concentration.P_offline.P.g.L...1...", "Penicillin.concentration.P.g.L."]
REFERENCE = ["Fault.reference.Fault_ref.Fault.ref.", "X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.",
             "X1..No.Raman.spec", "X1.Raman.spec.recorded", "X2.PAT.control.PAT_ref.PAT.ref.",
             "Batch.reference.Batch_ref.Batch.ref.", "Batch.ID", "Fault.flag"]
Y_SP = 0.9

EVOLVED = ["Aeration.rate.Fg.L.h.__mean_w20", "Time..h.__mean_w5", "Aeration.rate.Fg.L.h.__mean_w5", "Heating.water.flow.rate.Fh.L.h.__mean_max_change", "Agitator.RPM.RPM.RPM.__mean_w35", "Agitator.RPM.RPM.RPM.__mean_w10", "Time..h.__mean_w10", "Aeration.rate.Fg.L.h.__mean_trend", "Dissolved.oxygen.concentration.DO2.mg.L.__mean_w20", "Aeration.rate.Fg.L.h.__mean_max_change", "raman_slope_trend", "Oxygen.Uptake.Rate.OUR..g.min...1...__mean_trend", "Acid.flow.rate.Fa.L.h.__mean_w5", "Water.for.injection.dilution.Fw.L.h.__mean_w35", "Agitator.RPM.RPM.RPM.__mean_w5", "Agitator.RPM.RPM.RPM.__mean_w20", "Oxygen.Uptake.Rate.OUR..g.min...1...__mean_max_change", "Agitator.RPM.RPM.RPM.__mean_max_change", "Acid.flow.rate.Fa.L.h.__mean_w20", "Aeration.rate.Fg.L.h.__mean_w35", "Aeration.rate.Fg.L.h.__mean_w10", "NH_3.concentration.off.line.NH3_offline.NH3..g.L...1...__mean_trend", "temp_stability_w10", "Oxygen.in.percent.in.off.gas.O2.O2......__mean_max_change", "Dumped.broth.flow.Fremoved.L.h.__mean_w5", "Oil.flow.Foil.L.hr.__mean_w10", "Oxygen.Uptake.Rate.OUR..g.min...1...__mean_early_late_diff", "Dissolved.oxygen.concentration.DO2.mg.L.__mean_w5", "Water.for.injection.dilution.Fw.L.h.__mean_w10", "Heating.water.flow.rate.Fh.L.h.__mean_w20", "Vessel.Volume.V.L.__mean_w20", "Base.flow.rate.Fb.L.h.__mean_trend", "Heating.water.flow.rate.Fh.L.h.__mean_trend", "Sugar.feed.rate.Fs.L.h.__mean_max_change", "NH_3.concentration.off.line.NH3_offline.NH3..g.L...1...__mean_w10", "Heating.cooling.water.flow.rate.Fc.L.h.__mean_w10", "Sugar.feed.rate.Fs.L.h.__mean_w20", "Aeration.rate.Fg.L.h.__mean_early_late_diff", "Base.flow.rate.Fb.L.h.__mean_w10", "Base.flow.rate.Fb.L.h.__mean_early_late_diff", "Oil.flow.Foil.L.hr.__mean_w5", "pH.pH.pH.__mean_w35", "Sugar.feed.rate.Fs.L.h.__mean_w10", "Offline.Biomass.concentratio.X_offline.X.g.L...1...__mean_w10", "Temperature.T.K.__mean_w10", "Heating.cooling.water.flow.rate.Fc.L.h.__mean_w5", "Acid.flow.rate.Fa.L.h.__mean_w35", "Air.head.pressure.pressure.bar.__mean_w35", "Agitator.RPM.RPM.RPM.__mean_trend", "Vessel.Weight.Wt.Kg.__mean_w10", "raman_slope_max_change", "Temperature.T.K.__mean_trend", "Base.flow.rate.Fb.L.h.__mean_max_change", "raman_curvature_trend", "Heating.water.flow.rate.Fh.L.h.__mean_w35", "Acid.flow.rate.Fa.L.h.__mean_max_change", "Sugar.feed.rate.Fs.L.h.__mean_trend", "raman_slope_early_late_diff", "Vessel.Volume.V.L.__mean_w5", "Acid.flow.rate.Fa.L.h.__mean_trend", "Dumped.broth.flow.Fremoved.L.h.__mean_max_change", "Substrate.concentration.S.g.L.__mean_w5", "Base.flow.rate.Fb.L.h.__mean_w35", "Offline.Biomass.concentratio.X_offline.X.g.L...1...__mean_trend", "Water.for.injection.dilution.Fw.L.h.__mean_w5", "Dumped.broth.flow.Fremoved.L.h.__mean_w35", "Dumped.broth.flow.Fremoved.L.h.__mean_w10", "Water.for.injection.dilution.Fw.L.h.__mean_trend", "Acid.flow.rate.Fa.L.h.__mean_w10", "Base.flow.rate.Fb.L.h.__mean_w20", "pH.pH.pH.__mean_w20", "do_consumption_rate_w20", "Dumped.broth.flow.Fremoved.L.h.__mean_w20", "PAA.concentration.offline.PAA_offline.PAA..g.L...1...__mean_w20", "PAA.concentration.offline.PAA_offline.PAA..g.L...1...__mean_max_change", "Ammonia.shots.NH3_shots.kgs.__mean_w35", "raman_slope_w35", "Base.flow.rate.Fb.L.h.__mean_w5", "Water.for.injection.dilution.Fw.L.h.__mean_w20", "Heating.cooling.water.flow.rate.Fc.L.h.__mean_w20", "ctrl_apc", "ctrl_operator", "ctrl_recipe"]

def robust(arr):
    a = arr.astype(float)
    a = a[~np.isnan(a) & ~np.isinf(a)]
    return a

def extract_features(df):
    process_cols = [c for c in df.columns if c not in SKIP + LEAKAGE + REFERENCE and not c.startswith("spc_")]
    process_cols = [c for c in process_cols if c not in LEAKAGE and c not in REFERENCE]
    raman_cols = [c for c in df.columns if c.startswith("spc_")]
    grouped = df.groupby(["batch_id", "window_pct"])
    window_features = []
    for (batch, window), group in grouped:
        feat = {"batch_id": batch, "window_pct": window}
        t = group["t_rel"].values if "t_rel" in group.columns else np.arange(len(group))
        for col in process_cols:
            if col in group.columns:
                v = robust(group[col].values)
                feat[f"{col}__mean"] = np.mean(v) if len(v) > 0 else 0.0
        raman_vals = []
        for col in raman_cols:
            if col in group.columns:
                v = robust(group[col].values)
                raman_vals.append(np.mean(v) if len(v) > 0 else 0.0)
        if len(raman_vals) > 0:
            raman_arr = np.array(raman_vals)
            x = np.arange(len(raman_arr))
            if np.std(x) > 0 and np.std(raman_arr) > 0:
                feat["raman_slope"] = np.polyfit(x, raman_arr, 1)[0]
            else:
                feat["raman_slope"] = 0.0
            if len(raman_arr) >= 2 and raman_arr[1] != 0:
                feat["raman_pc1_pc2_ratio"] = raman_arr[0] / abs(raman_arr[1])
            else:
                feat["raman_pc1_pc2_ratio"] = 0.0
            if len(raman_arr) >= 3:
                feat["raman_curvature"] = raman_arr[2] - 2*raman_arr[1] + raman_arr[0]
            else:
                feat["raman_curvature"] = 0.0
            feat["raman_energy"] = np.sum(raman_arr**2)
            raman_snv = (raman_arr - np.mean(raman_arr)) / (np.std(raman_arr) + 1e-8)
            if np.std(x) > 0:
                feat["aa_r_snv_slope"] = np.polyfit(x, raman_snv, 1)[0]
            else:
                feat["aa_r_snv_slope"] = 0.0
            if len(raman_snv) >= 3:
                feat["aa_r_snv_curve"] = raman_snv[2] - 2*raman_snv[1] + raman_snv[0]
            else:
                feat["aa_r_snv_curve"] = 0.0
            feat["aa_r_snv_energy"] = np.sum(raman_snv**2)
        has_Fh = "Heating.water.flow.rate.Fh.L.h." in group.columns
        has_Fc = "Heating.cooling.water.flow.rate.Fc.L.h." in group.columns
        has_DO = "Dissolved.oxygen.concentration.DO2.mg.L." in group.columns
        has_T = "Temperature.T.K." in group.columns
        if has_Fh and has_Fc:
            fh = robust(group["Heating.water.flow.rate.Fh.L.h."].values)
            fc = robust(group["Heating.cooling.water.flow.rate.Fc.L.h."].values)
            ml = min(len(fh), len(fc))
            feat["heat_flow_net"] = np.mean(fh[:ml] - fc[:ml]) if ml > 0 else 0.0
        else:
            feat["heat_flow_net"] = 0.0
        if has_T:
            temp = robust(group["Temperature.T.K."].values)
            feat["temp_stability"] = np.std(temp) / (abs(np.mean(temp)) + 1e-8) if len(temp) > 1 else 0.0
        else:
            feat["temp_stability"] = 0.0
        has_Fb = "Base.flow.rate.Fb.L.h." in group.columns
        has_Fa = "Acid.flow.rate.Fa.L.h." in group.columns
        if has_Fb and has_Fa:
            fb = robust(group["Base.flow.rate.Fb.L.h."].values)
            fa = robust(group["Acid.flow.rate.Fa.L.h."].values)
            feat["base_acid_ratio"] = np.mean(fb) / (abs(np.mean(fa)) + 1e-8) if len(fb) > 0 and len(fa) > 0 else 0.0
        else:
            feat["base_acid_ratio"] = 0.0
        if has_DO and len(t) > 1:
            do_v = robust(group["Dissolved.oxygen.concentration.DO2.mg.L."].values)
            if len(do_v) > 1 and np.std(t[:len(do_v)]) > 0:
                feat["do_consumption_rate"] = abs(np.polyfit(t[:len(do_v)], do_v, 1)[0])
            else:
                feat["do_consumption_rate"] = 0.0
        else:
            feat["do_consumption_rate"] = 0.0
        has_RPM = "Agitator.RPM.RPM.RPM." in group.columns
        if has_RPM and has_DO:
            rpm = robust(group["Agitator.RPM.RPM.RPM."].values)
            do_v2 = robust(group["Dissolved.oxygen.concentration.DO2.mg.L."].values)
            ml = min(len(rpm), len(do_v2))
            feat["rpm_per_do"] = np.mean(rpm[:ml]) / (np.mean(do_v2[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat["rpm_per_do"] = 0.0
        has_OUR = "Oxygen.Uptake.Rate.OUR..g.min...1..." in group.columns
        has_Fg = "Aeration.rate.Fg.L.h." in group.columns
        if has_OUR and has_Fg:
            our_v = robust(group["Oxygen.Uptake.Rate.OUR..g.min...1..."].values)
            fg_v = robust(group["Aeration.rate.Fg.L.h."].values)
            ml = min(len(our_v), len(fg_v))
            feat["our_per_aeration"] = np.mean(our_v[:ml]) / (np.mean(fg_v[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat["our_per_aeration"] = 0.0
        has_SF = "Sugar.feed.rate.Fs.L.h." in group.columns
        has_Oil = "Oil.flow.Foil.L.hr." in group.columns
        if has_SF:
            sf = robust(group["Sugar.feed.rate.Fs.L.h."].values)
            if len(sf) > 0:
                carbon_in = np.mean(sf) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(sf)
                if has_Oil:
                    oil = robust(group["Oil.flow.Foil.L.hr."].values)
                    if len(oil) > 0:
                        carbon_in += np.mean(oil) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(oil)
                feat["aa_mass_bal"] = carbon_in * Y_SP
            else:
                feat["aa_mass_bal"] = 0.0
        else:
            feat["aa_mass_bal"] = 0.0
        window_features.append(feat)

    df_w = pd.DataFrame(window_features)
    base_names = [c for c in df_w.columns if c not in ["batch_id", "window_pct"]]
    results = []
    for batch in df_w["batch_id"].unique():
        bd = df_w[df_w["batch_id"] == batch]
        feat = {"batch_id": batch}
        def get_vals(col):
            vals = []
            for w in [5, 10, 20, 35]:
                wd = bd[bd["window_pct"] == w]
                if len(wd) > 0:
                    v = wd[col].values[0]
                    vals.append(v if not (np.isnan(v) or np.isinf(v)) else 0.0)
                else:
                    vals.append(0.0)
            return np.array(vals)
        for col in base_names:
            vals = get_vals(col)
            for i, w in enumerate([5, 10, 20, 35]):
                feat[f"{col}_w{w}"] = vals[i]
            if np.std(vals) > 1e-8:
                x = np.array([5, 10, 20, 35])
                if np.std(x) > 0 and np.std(vals) > 0:
                    feat[f"{col}_trend"] = np.polyfit(x, vals, 1)[0]
                else:
                    feat[f"{col}_trend"] = 0.0
                feat[f"{col}_max_change"] = np.max(np.abs(np.diff(vals))) if len(vals) > 1 else 0.0
                feat[f"{col}_early_late_diff"] = vals[-1] - vals[0]
            else:
                feat[f"{col}_trend"] = 0.0
                feat[f"{col}_max_change"] = 0.0
                feat[f"{col}_early_late_diff"] = 0.0
        results.append(feat)
    features = pd.DataFrame(results)
    fc = [c for c in features.columns if c not in ["batch_id"]]
    features[fc] = features[fc].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e6, 1e6)
    ctrl_info = df[["batch_id", "control_type"]].drop_duplicates()
    features = features.merge(ctrl_info, on="batch_id", how="left")
    ctrl_dummies = pd.get_dummies(features["control_type"], prefix="ctrl")
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=["control_type"])
    sample_ids = df[["batch_id", "sample_id"]].drop_duplicates()
    features = features.merge(sample_ids, on="batch_id", how="left")
    keep = ["sample_id", "batch_id"] + [c for c in EVOLVED if c in features.columns]
    features = features[keep]
    return features
