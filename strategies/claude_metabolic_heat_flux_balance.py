# Name: metabolic_heat_flux_balance
# Hypothesis: Combine process variables into physics-based metabolic heat generation and oxygen uptake rate features that capture the thermodynamic state of the fermentation across time windows
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def extract_features(df):
    df = df.copy()
    # Drop leakage and reference columns if present
    cols_to_drop = [c for c in LEAKAGE + REFERENCE + SKIP if c in df.columns]
    df = df.drop(columns=cols_to_drop, errors='ignore')
    
    # Get process variable columns (non-Raman)
    process_cols = [c for c in df.columns if not c.startswith('spc_') and c not in ['sample_id', 'batch_id', 'window_pct', 'step_idx', 't_rel']]
    raman_cols = [c for c in df.columns if c.startswith('spc_')]
    
    # Group by sample and window
    def safe_mean(x):
        return x.replace([np.inf, -np.inf], np.nan).mean()
    
    def safe_std(x):
        return x.replace([np.inf, -np.inf], np.nan).std()
    
    def safe_sum(x):
        return x.replace([np.inf, -np.inf], np.nan).sum()
    
    # Identify key process variables
    temp_col = 'Temperature.T_.C.'
    ph_col = 'pOH.pH.'
    rpm_col = 'Agitator.RPM.RPM.RPM.'
    aeration_col = 'Aeration.rate.Fg.L.h.'
    sugar_feed_col = 'Sugar.feed.rate.Fs.L.h.'
    base_flow_col = 'Base.flow.rate.Fb.L.h.'
    heating_col = 'Heating.water.flow.rate.Fh.L.h.'
    cooling_col = 'Cooling.water.flow.rate.Fc.L.h.'
    dumped_col = 'Dumped.broth.flow.Fremoved.L.h.'
    water_col = 'Water.for.injection.dilution.Fw.L.h.'
    ph2_col = 'pOH.pH.2'
    do_col = 'Dissolved.Oxygen.DO._.'
    co2_col = 'CO2...g.L.'
    air_head_pressure_col = 'Air.head.pressure.pressure.bar.'
    
    # Get available columns
    available_cols = {col: col for col in process_cols}
    
    # Compute per-window aggregated features
    window_agg = df.groupby(['sample_id', 'window_pct']).agg({
        **{c: [safe_mean, safe_std] for c in process_cols},
        **{f'{c}_first': (c, lambda x: x.iloc[0]) for c in process_cols},
        **{f'{c}_last': (c, lambda x: x.iloc[-1]) for c in process_cols}
    })
    window_agg.columns = ['_'.join(col).strip() for col in window_agg.columns]
    window_agg = window_agg.reset_index()
    
    # Pivot windows to get features for each window
    features_list = []
    for w in [5, 10, 20, 35]:
        w_data = window_agg[window_agg['window_pct'] == w].copy()
        if w_data.empty:
            continue
        w_data = w_data.add_prefix(f'w{w}_')
        w_data = w_data.rename(columns={f'w{w}_sample_id': 'sample_id'})
        features_list.append(w_data)
    
    # Merge windows
    features = features_list[0]
    for f in features_list[1:]:
        features = features.merge(f, on='sample_id', how='outer')
    
    # Add batch_id
    batch_map = df[['sample_id', 'batch_id']].drop_duplicates()
    features = features.merge(batch_map, on='sample_id', how='left')
    
    # Create physics-based features
    # 1. Heat generation rate (proportional to oxygen uptake × temperature difference)
    for w in [5, 10, 20, 35]:
        w_prefix = f'w{w}_'
        for var in [aeration_col, sugar_feed_col, base_flow_col, heating_col, cooling_col, rpm_col, temp_col, do_col, co2_col, ph_col, dumped_col, water_col, air_head_pressure_col]:
            mean_col = f'{w_prefix}{var}_safe_mean'
            std_col = f'{w_prefix}{var}_safe_std'
            if mean_col in features.columns:
                # Heat balance: heating - cooling
                if heating_col in var and cooling_col in var:
                    pass  # skip combined
                elif 'Heating' in var:
                    cool_mean = f'{w_prefix}{cooling_col}_safe_mean'
                    if cool_mean in features.columns:
                        features[f'heat_balance_w{w}'] = features[mean_col] - features[cool_mean]
    
    # 2. Metabolic quotients: oxygen uptake / CO2 production ratio
    for w in [5, 10, 20, 35]:
        w_prefix = f'w{w}_'
        do_mean = f'{w_prefix}{do_col}_safe_mean'
        co2_mean = f'{w_prefix}{co2_col}_safe_mean'
        aeration_mean = f'{w_prefix}{aeration_col}_safe_mean'
        if do_mean in features.columns and co2_mean in features.columns:
            features[f'respiratory_quotient_w{w}'] = features[do_mean] / (features[co2_mean] + 1e-8)
        if aeration_mean in features.columns and do_mean in features.columns:
            features[f'oxygen_transfer_w{w}'] = features[aeration_mean] * features[do_mean]
    
    # 3. Sugar feed normalized by aeration (metabolic efficiency)
    for w in [5, 10, 20, 35]:
        w_prefix = f'w{w}_'
        sugar_mean = f'{w_prefix}{sugar_feed_col}_safe_mean'
        aeration_mean = f'{w_prefix}{aeration_col}_safe_mean'
        rpm_mean = f'{w_prefix}{rpm_col}_safe_mean'
        if sugar_mean in features.columns and aeration_mean in features.columns:
            features[f'sugar_to_air_w{w}'] = features[sugar_mean] / (features[aeration_mean] + 1e-8)
        if sugar_mean in features.columns and rpm_mean in features.columns:
            features[f'sugar_to_power_w{w}'] = features[sugar_mean] * features[rpm_mean]
    
    # 4. Base addition relative to pH (buffering capacity)
    for w in [5, 10, 20, 35]:
        w_prefix = f'w{w}_'
        base_mean = f'{w_prefix}{base_flow_col}_safe_mean'
        ph_mean = f'{w_prefix}{ph_col}_safe_mean'
        if base_mean in features.columns and ph_mean in features.columns:
            features[f'base_per_ph_w{w}'] = features[base_mean] / (features[ph_mean] + 1e-8)
    
    # 5. Dumped broth fraction (broth removal relative to total)
    for w in [5, 10, 20, 35]:
        w_prefix = f'w{w}_'
        dumped_mean = f'{w_prefix}{dumped_col}_safe_mean'
        water_mean = f'{w_prefix}{water_col}_safe_mean'
        if dumped_mean in features.columns and water_mean in features.columns:
            features[f'removal_dilution_ratio_w{w}'] = features[dumped_mean] / (features[water_mean] + 1e-8)
    
    # 6. Temperature control effort (heating + cooling variability)
    for w in [5, 10, 20, 35]:
        w_prefix = f'w{w}_'
        heat_std = f'{w_prefix}{heating_col}_safe_std'
        cool_std = f'{w_prefix}{cooling_col}_safe_std'
        if heat_std in features.columns and cool_std in features.columns:
            features[f'temp_control_effort_w{w}'] = features[heat_std] + features[cool_std]
    
    # 7. Raman spectral features: first few PCs' mean and variance
    for raman_col in raman_cols[:10]:  # First 10 PCs
        for w in [5, 10, 20, 35]:
            w_prefix = f'w{w}_'
            col_name = f'{w_prefix}{raman_col}_safe_mean'
            if col_name in features.columns:
                features[f'raman_{raman_col}_w{w}'] = features[col_name]
    
    # 8. Window-to-window trends
    for var in [aeration_col, sugar_feed_col, base_flow_col, rpm_col, temp_col, do_col, co2_col, ph_col, heating_col, cooling_col, dumped_col, water_col, air_head_pressure_col]:
        mean_cols = []
        for w in [5, 10, 20, 35]:
            col = f'w{w}_{var}_safe_mean'
            if col in features.columns:
                mean_cols.append((w, col))
        if len(mean_cols) >= 2:
            # Early vs late difference
            early_col = mean_cols[0][1]
            late_col = mean_cols[-1][1]
            features[f'{var}_early_late_diff'] = features[late_col] - features[early_col]
            # Trend (linear slope)
            x_vals = np.array([m[0] for m in mean_cols])
            y_vals = features[[m[1] for m in mean_cols]].values
            slopes = np.apply_along_axis(lambda y: np.polyfit(x_vals, y, 1)[0] if np.all(np.isfinite(y)) else 0, 1, y_vals)
            features[f'{var}_trend'] = slopes
    
    # 9. Cross-window interactions: multiply key features by window_pct
    for var in [aeration_col, sugar_feed_col, base_flow_col, rpm_col, do_col, co2_col]:
        for w in [5, 10, 20, 35]:
            col = f'w{w}_{var}_safe_mean'
            if col in features.columns:
                features[f'{var}_w{w}_scaled'] = features[col] * (w / 100.0)
    
    # Remove non-feature columns
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    
    # Handle infinities and NaNs
    features = features.replace([np.inf, -np.inf], np.nan)
    features[feature_cols] = features[feature_cols].fillna(0)
    
    # Ensure we don't exceed 80 features
    if len(feature_cols) > 80:
        # Keep first 80 features by name
        keep_cols = feature_cols[:80]
        features = features[['sample_id', 'batch_id'] + keep_cols]
    
    return features[['sample_id', 'batch_id'] + [c for c in features.columns if c not in ['sample_id', 'batch_id']]]