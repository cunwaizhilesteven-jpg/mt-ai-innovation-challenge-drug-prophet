# Name: v46_cross_window_pseudo
# Hypothesis: Cross-window delta + higher-order stats break the 3.81 wall.
import pandas as pd
import numpy as np
import json
from pathlib import Path

SKIP = {"sample_id", "batch_id", "control_type", "control_type_id", "window_pct", "step_idx", "t_rel"}
ALL_W = [5, 10, 20, 35]

# Pre-define all possible physics column names so they always exist (NaN if missing)
PHYSICS_COLS = []
for p in ALL_W:
    for feat in ["ph_min", "ph_std", "ph_skew", "ph_kurt",
                 "rpm_std", "rpm_skew", "rpm_min",
                 "do_skew", "do_kurt", "do_max", "do_min",
                 "temp_skew", "temp_std",
                 "heat_max", "heat_std",
                 "vol_mean", "wt_mean",
                 "nh3_mean"]:
        PHYSICS_COLS.append(f"{feat}_w{p}")

for nm in ["do", "our", "base", "feed", "acid", "aer"]:
    for i in range(3):
        PHYSICS_COLS.append(f"{nm}_delta_{ALL_W[i]}_{ALL_W[i+1]}")
    PHYSICS_COLS.append(f"{nm}_delta_5_35")

PHYSICS_COLS += ["our_per_do_w35", "our_per_do_w20", "our_per_do_trend",
                 "feed_base_ratio_w35", "feed_base_ratio_w20", "feed_base_ratio_trend",
                 "sugar_per_do_w35", "sugar_per_do_trend",
                 "our_per_aeration_w35", "our_per_aeration_trend",
                 "aa_mass_bal_w35", "aa_mass_bal_trend",
                 "base_acid_ratio_w35", "base_acid_ratio_trend",
                 "feed_base_accel", "heat_flow_net_w35"]

PHYSICS_COLS = list(dict.fromkeys(PHYSICS_COLS))  # deduplicate, preserve order


def _gv(w, var, p):
    if p in w and var in w[p].columns:
        return w[p][var].mean()
    return np.nan


def derive_features(df):
    """Derive physics features per batch."""
    res_list = []
    for sid, grp in df.groupby("batch_id", sort=False):
        grp = grp.sort_values("window_pct")
        wins = sorted(grp["window_pct"].unique())
        w = {p: grp[grp["window_pct"] == p] for p in wins}
        has4 = len(wins) == 4 and all(p in w for p in ALL_W)
        feat = {"batch_id": sid}

        # Per-window features (only for available windows)
        for p in wins:
            if "pH.pH.pH." in df.columns:
                ph = w[p]["pH.pH.pH."].dropna()
                if len(ph) > 1:
                    feat[f"ph_min_w{p}"] = ph.min()
                    feat[f"ph_std_w{p}"] = ph.std()
                    feat[f"ph_skew_w{p}"] = ph.skew()
                    pk = ph.kurtosis()
                    if not np.isnan(pk):
                        feat[f"ph_kurt_w{p}"] = pk

            if "Agitator.RPM.RPM.RPM." in df.columns:
                rpm = w[p]["Agitator.RPM.RPM.RPM."].dropna()
                if len(rpm) > 1:
                    feat[f"rpm_std_w{p}"] = rpm.std()
                    rsk = rpm.skew()
                    if not np.isnan(rsk):
                        feat[f"rpm_skew_w{p}"] = rsk
                    feat[f"rpm_min_w{p}"] = rpm.min()

            if "Dissolved.oxygen.concentration.DO2.mg.L." in df.columns:
                doc = w[p]["Dissolved.oxygen.concentration.DO2.mg.L."].dropna()
                if len(doc) > 1:
                    dsk = doc.skew()
                    if not np.isnan(dsk):
                        feat[f"do_skew_w{p}"] = dsk
                    dk = doc.kurtosis()
                    if not np.isnan(dk):
                        feat[f"do_kurt_w{p}"] = dk
                    feat[f"do_max_w{p}"] = doc.max()
                    feat[f"do_min_w{p}"] = doc.min()

            if "Temperature.T.K." in df.columns:
                tcol = w[p]["Temperature.T.K."].dropna()
                if len(tcol) > 1:
                    tsk = tcol.skew()
                    if not np.isnan(tsk):
                        feat[f"temp_skew_w{p}"] = tsk
                    feat[f"temp_std_w{p}"] = tcol.std()

            if "Generated.heat.Q.kJ." in df.columns:
                hcol = w[p]["Generated.heat.Q.kJ."].dropna()
                if len(hcol) > 1:
                    feat[f"heat_max_w{p}"] = hcol.max()
                    feat[f"heat_std_w{p}"] = hcol.std()

            if "Vessel.Volume.V.L." in df.columns:
                vol = w[p]["Vessel.Volume.V.L."].dropna()
                if len(vol):
                    feat[f"vol_mean_w{p}"] = vol.mean()
            if "Vessel.Weight.Wt.Kg." in df.columns:
                wt = w[p]["Vessel.Weight.Wt.Kg."].dropna()
                if len(wt):
                    feat[f"wt_mean_w{p}"] = wt.mean()

        # 4-window physics + cross-window deltas
        if has4:
            do = {p: _gv(w, "Dissolved.oxygen.concentration.DO2.mg.L.", p) for p in ALL_W}
            our = {p: _gv(w, "Oxygen.Uptake.Rate.OUR..g.min...1...", p) for p in ALL_W}
            base = {p: _gv(w, "Base.flow.rate.Fb.L.h.", p) for p in ALL_W}
            feed = {p: _gv(w, "Sugar.feed.rate.Fs.L.h.", p) for p in ALL_W}
            acid = {p: _gv(w, "Acid.flow.rate.Fa.L.h.", p) for p in ALL_W}
            aer = {p: _gv(w, "Aeration.rate.Fg.L.h.", p) for p in ALL_W}

            has_do = all(not np.isnan(do[p]) for p in ALL_W)
            has_our = all(not np.isnan(our[p]) for p in ALL_W)
            has_feed = all(not np.isnan(feed[p]) and not np.isnan(base[p]) for p in ALL_W)
            has_aer = all(not np.isnan(aer[p]) for p in ALL_W)
            has_acid = all(not np.isnan(acid[p]) for p in ALL_W)

            if has_do and has_our:
                feat["our_per_do_w35"] = our[35] / max(do[35], 1e-6)
                feat["our_per_do_w20"] = our[20] / max(do[20], 1e-6)
                feat["our_per_do_trend"] = (our[35] - our[5]) / max(do[20], 1e-6)
            if has_feed:
                feat["feed_base_ratio_w35"] = feed[35] / max(base[35], 1e-8)
                feat["feed_base_ratio_w20"] = feed[20] / max(base[20], 1e-8)
                slpf = np.polyfit(ALL_W, [feed[p] for p in ALL_W], 1)[0]
                slpb = np.polyfit(ALL_W, [base[p] for p in ALL_W], 1)[0]
                feat["feed_base_ratio_trend"] = slpf / max(slpb + 0.001, 1e-8)
            if has_do and has_feed:
                st = np.polyfit(ALL_W, [feed[p] for p in ALL_W], 1)[0]
                feat["sugar_per_do_w35"] = feed[35] / max(do[35], 1e-6)
                feat["sugar_per_do_trend"] = st / max(do[20], 1e-6)
            if has_our and has_aer:
                at = np.polyfit(ALL_W, [aer[p] for p in ALL_W], 1)[0]
                feat["our_per_aeration_w35"] = our[35] / max(aer[35], 1e-6)
                feat["our_per_aeration_trend"] = (our[35] - our[5]) / max(at + 0.001, 1e-6)
            if has_feed:
                aa_in = sum(feed[p] for p in ALL_W)
                feat["aa_mass_bal_w35"] = aa_in / max(feed[5], 1e-6)
                feat["aa_mass_bal_trend"] = aa_in / max(feed[5], 1e-6)
            if has_acid and has_feed:
                feat["base_acid_ratio_w35"] = base[35] / max(acid[35], 1e-8)
                slpa = np.polyfit(ALL_W, [acid[p] for p in ALL_W], 1)[0]
                feat["base_acid_ratio_trend"] = slpf / max(slpa + 0.01, 1e-8)
            if has_do and has_feed and "Temperature.T.K." in df.columns:
                feat["heat_flow_net_w35"] = w[35]["Generated.heat.Q.kJ."].mean() / max(w[35]["Temperature.T.K."].mean() - w[5]["Temperature.T.K."].mean() + 0.1, 0.01)

            # Cross-window deltas
            for nm, vs in [("do", do), ("our", our), ("base", base), ("feed", feed), ("acid", acid), ("aer", aer)]:
                if all(not np.isnan(vs[p]) for p in ALL_W):
                    for i in range(3):
                        feat[f"{nm}_delta_{ALL_W[i]}_{ALL_W[i+1]}"] = vs[ALL_W[i+1]] - vs[ALL_W[i]]
                    feat[f"{nm}_delta_5_35"] = vs[35] - vs[5]
            if has_feed:
                fb = {p: feed[p] / max(base[p], 1e-8) for p in ALL_W}
                feat["feed_base_accel"] = fb[35] - 2 * fb[20] + fb[10]

        res_list.append(feat)

    res = pd.DataFrame(res_list)
    # Fill all pre-defined physics columns (NaN if not computed)
    for c in PHYSICS_COLS:
        if c not in res.columns:
            res[c] = np.nan
    return res if "batch_id" in res.columns else pd.DataFrame({"batch_id": []})


def extract_features(series_df):
    """Main feature extraction. Same columns regardless of input."""
    df = series_df.copy()
    result = df[["sample_id", "batch_id", "control_type"]].drop_duplicates().copy()

    # 1. Physics features (all PHYSICS_COLS guaranteed to exist)
    physics = derive_features(df)
    for c in physics.columns:
        if c != "batch_id" and c not in result.columns:
            result[c] = physics[c].values if len(physics) == len(result) else np.nan

    # 2. Per-window mean aggregations
    sensors = [c for c in df.columns if c not in SKIP and not c.startswith("spc_")]
    for var in sensors:
        for w in ALL_W:
            sub = df[df["window_pct"] == w]
            if sub[var].nunique() <= 2:
                continue
            col = var + "__mean_w" + str(w)
            if col not in result.columns:
                agg = sub.groupby("batch_id")[var].mean()
                result = result.merge(agg.reset_index().rename(columns={var: col}), on="batch_id", how="left")

    # 3. Trend features
    for var in sensors:
        if var in {"control_type", "control_type_id", "Time..h."}:
            continue
        col = var + "__mean_trend"
        if col in result.columns:
            continue
        try:
            tr = df.groupby("batch_id")[var].apply(
                lambda x: np.polyfit(range(len(x)), x.values, 1)[0] if len(x) > 1 else 0)
            result = result.merge(tr.reset_index().rename(columns={var: col}), on="batch_id", how="left")
        except Exception:
            pass

    # 4. Max change
    for key in ["OUR", "DO2", "RPM.", "Fg.L", "Fh.L", "Fs.L", "Fb.L", "Q.kJ", "Fa.L"]:
        matching = [c for c in sensors if key in c]
        for v in matching:
            col = v + "__mean_max_change"
            if col in result.columns:
                continue
            try:
                mc = df.groupby("batch_id")[v].apply(
                    lambda x: x.max() - x.min() if len(x) > 1 else 0)
                result = result.merge(mc.reset_index().rename(columns={v: col}), on="batch_id", how="left")
            except Exception:
                pass

    # 5. Early/late differences
    for key in ["Fg.L.h", "OUR", "Fb.L.h", "DO2.mg.L", "RPM.RPM", "Q.kJ", "Fh.L.h", "Fw.L.h", "Fa.L.h"]:
        matching = [c for c in sensors if key in c]
        for v in matching:
            col = v + "__early_late_diff"
            if col in result.columns:
                continue
            try:
                w5 = df[df["window_pct"] == 5].groupby("batch_id")[v].mean()
                w35 = df[df["window_pct"] == 35].groupby("batch_id")[v].mean()
                delta = (w35 - w5).rename(col)
                result = result.merge(delta.reset_index(), on="batch_id", how="left")
            except Exception:
                pass

    # 6. Raman
    raman_cols = [c for c in df.columns if "raman" in c.lower()]
    if raman_cols:
        try:
            mz = [float(c.split("_")[1]) for c in raman_cols]
            Xr = np.column_stack([mz, np.ones(len(mz))])
            slopes = df[raman_cols].apply(lambda row: np.linalg.lstsq(Xr, row.values, rcond=None)[0][0], axis=1)
            dfr = df.copy()
            dfr["raman_slope"] = slopes
            result["raman_slope_trend"] = dfr.groupby("batch_id")["raman_slope"].mean().values
            result["raman_slope_max_change"] = dfr.groupby("batch_id")["raman_slope"].apply(
                lambda x: x.max() - x.min()).values
            if len(mz) >= 3:
                Xc = np.column_stack([mz**2, mz, np.ones(len(mz))])
                curves = df[raman_cols].apply(lambda row: np.linalg.lstsq(Xc, row.values, rcond=None)[0][0], axis=1)
                dfr["raman_curve"] = curves
                result["raman_curvature_trend"] = dfr.groupby("batch_id")["raman_curve"].mean().values
        except Exception:
            pass

    # 7. Control type dummies
    ctrl_dummies = pd.get_dummies(result["control_type"], prefix="ctrl")
    for c in ctrl_dummies.columns:
        result[c] = ctrl_dummies[c].values

    # 8. Add missing ranking features
    try:
        import importlib
        cm = importlib.import_module("config")
        rp = cm.ROOT / "runs" / "feature_ranking_10fold.json"
        if rp.exists():
            rank = json.loads(rp.read_text())
            for ft in rank.get("top_80", []):
                if ft in result.columns:
                    continue
                parts = ft.split("__")
                if len(parts) < 2:
                    continue
                vb = parts[0]
                if vb not in df.columns:
                    continue
                w_ = None
                for p in parts:
                    if p.startswith("w"):
                        try:
                            w_ = int(p[1:])
                        except ValueError:
                            pass
                if w_ is None:
                    try:
                        w_ = int(parts[-1][1:])
                    except (ValueError, IndexError):
                        pass
                if w_ is not None and w_ in ALL_W:
                    sub = df[df["window_pct"] == w_]
                    try:
                        val = sub.groupby("batch_id")[vb].mean()
                        result = result.merge(val.reset_index().rename(columns={vb: ft}), on="batch_id", how="left")
                    except Exception:
                        pass
    except Exception:
        pass

    # 9. Deduplicate
    result = result.loc[:, ~result.columns.duplicated()]
    return result
