# Name: physics_integrated_mass_energy_balance
# Hypothesis: By computing first-principles mass and energy balance features from raw process variables, we capture the underlying metabolic state driving penicillin production better than purely statistical summaries.
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def extract_features(df):
    # Copy to avoid modifying original
    X = df.copy()
    
    # Basic process variables (non-Raman, non-skip, non-leakage)
    process_vars = [c for c in X.columns if c not in SKIP + LEAKAGE + REFERENCE + ['spc_'] and not c.startswith('spc_')]
    
    # Remove batch-level metadata that aren't features
    batch_meta = ['batch_id', 'control_type', 'control_type_id', 'window_pct', 'sample_id']
    
    # Handle time
    if 't_rel' in X.columns:
        X['t_rel'] = X['t_rel'].fillna(0)
    if 'window_pct' in X.columns:
        X['window_pct'] = X['window_pct'].fillna(0)
    
    # Group by batch for time-series computations
    batch_groups = X.groupby('batch_id')
    
    features_list = []
    
    for batch_id, group in batch_groups:
        batch_features = {'batch_id': batch_id}
        
        # Sort by time
        group = group.sort_values('t_rel').reset_index(drop=True)
        
        # Ensure we have data
        if len(group) == 0:
            continue
        
        # Get window percentages if available
        if 'window_pct' in group.columns:
            windows = group['window_pct'].unique()
        else:
            windows = [0.05, 0.10, 0.20, 0.35]
        
        # For each process variable, compute physics-inspired features
        for var in process_vars:
            vals = group[var].values
            if len(vals) == 0:
                continue
            vals = np.array(vals, dtype=float)
            # Handle missing/inf
            vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Basic statistics
            batch_features[f'{var}__mean'] = np.mean(vals)
            batch_features[f'{var}__std'] = np.std(vals)
            batch_features[f'{var}__min'] = np.min(vals)
            batch_features[f'{var}__max'] = np.max(vals)
            
            # Rate of change (first difference) - mass flow rate proxy
            diff = np.diff(vals)
            if len(diff) > 0:
                batch_features[f'{var}__mean_diff'] = np.mean(diff)
                batch_features[f'{var}__max_diff'] = np.max(np.abs(diff))
                batch_features[f'{var}__std_diff'] = np.std(diff)
            
            # Integral approximation (trapezoidal) - total mass/energy added
            if 't_rel' in group.columns:
                t = group['t_rel'].values
                t = np.nan_to_num(t, nan=0.0)
                if len(t) > 1:
                    integral = np.trapz(vals, t)
                    batch_features[f'{var}__integral'] = integral
                    # Rate of integral change
                    if len(diff) > 0 and len(t) > 1:
                        dt = np.diff(t)
                        dt = np.maximum(dt, 1e-6)
                        rate = diff / dt
                        batch_features[f'{var}__mean_rate'] = np.mean(rate)
                        batch_features[f'{var}__max_rate'] = np.max(np.abs(rate))
        
        # Compute mass balance features from key process variables
        # Sugar feed rate (substrate) - Fs
        if 'Sugar.feed.rate.Fs.L.h.' in process_vars:
            fs_vals = group['Sugar.feed.rate.Fs.L.h.'].values
            fs_vals = np.nan_to_num(fs_vals, nan=0.0)
            batch_features['sugar_integral'] = np.trapz(fs_vals, t) if 't_rel' in group.columns else np.sum(fs_vals)
            batch_features['sugar_mean'] = np.mean(fs_vals)
            # Rate of sugar addition
            if len(fs_vals) > 1:
                fs_diff = np.diff(fs_vals)
                batch_features['sugar_diff_mean'] = np.mean(fs_diff)
                batch_features['sugar_diff_std'] = np.std(fs_diff)
        
        # Aeration rate (oxygen supply) - Fg
        if 'Aeration.rate.Fg.L.h.' in process_vars:
            fg_vals = group['Aeration.rate.Fg.L.h.'].values
            fg_vals = np.nan_to_num(fg_vals, nan=0.0)
            batch_features['aeration_integral'] = np.trapz(fg_vals, t) if 't_rel' in group.columns else np.sum(fg_vals)
            batch_features['aeration_mean'] = np.mean(fg_vals)
            # Oxygen supply rate change
            if len(fg_vals) > 1:
                fg_diff = np.diff(fg_vals)
                batch_features['aeration_diff_mean'] = np.mean(fg_diff)
                batch_features['aeration_diff_std'] = np.std(fg_diff)
        
        # Agitator power (mixing energy) - RPM
        if 'Agitator.RPM.RPM.RPM.' in process_vars:
            rpm_vals = group['Agitator.RPM.RPM.RPM.'].values
            rpm_vals = np.nan_to_num(rpm_vals, nan=0.0)
            batch_features['rpm_mean'] = np.mean(rpm_vals)
            batch_features['rpm_std'] = np.std(rpm_vals)
            # Power proxy = RPM^3 (for turbulent mixing)
            power = rpm_vals ** 3
            batch_features['power_mean'] = np.mean(power)
            batch_features['power_integral'] = np.trapz(power, t) if 't_rel' in group.columns else np.sum(power)
        
        # Heat-related (if available)
        if 'Heating.water.flow.rate.Fh.L.h.' in process_vars:
            fh_vals = group['Heating.water.flow.rate.Fh.L.h.'].values
            fh_vals = np.nan_to_num(fh_vals, nan=0.0)
            batch_features['heat_flow_mean'] = np.mean(fh_vals)
            batch_features['heat_integral'] = np.trapz(fh_vals, t) if 't_rel' in group.columns else np.sum(fh_vals)
            if len(fh_vals) > 1:
                fh_diff = np.diff(fh_vals)
                batch_features['heat_diff_mean'] = np.mean(fh_diff)
        
        # Base flow (pH control)
        if 'Base.flow.rate.Fb.L.h.' in process_vars:
            fb_vals = group['Base.flow.rate.Fb.L.h.'].values
            fb_vals = np.nan_to_num(fb_vals, nan=0.0)
            batch_features['base_mean'] = np.mean(fb_vals)
            batch_features['base_integral'] = np.trapz(fb_vals, t) if 't_rel' in group.columns else np.sum(fb_vals)
        
        # Dumped broth (removed volume)
        if 'Dumped.broth.flow.Fremoved.L.h.' in process_vars:
            frem_vals = group['Dumped.broth.flow.Fremoved.L.h.'].values
            frem_vals = np.nan_to_num(frem_vals, nan=0.0)
            batch_features['removed_integral'] = np.trapz(frem_vals, t) if 't_rel' in group.columns else np.sum(frem_vals)
            batch_features['removed_mean'] = np.mean(frem_vals)
        
        # Mass balance: sugar_in - removed_broth (net substrate)
        if 'sugar_integral' in batch_features and 'removed_integral' in batch_features:
            batch_features['net_substrate'] = batch_features['sugar_integral'] - batch_features['removed_integral']
        
        # Energy balance: heat_in + power_equivalent (mixing) - aeration_cooling
        if 'heat_integral' in batch_features and 'power_integral' in batch_features:
            # Aeration contributes cooling, subtract its effect
            if 'aeration_integral' in batch_features:
                batch_features['net_energy'] = batch_features['heat_integral'] + batch_features['power_integral'] - 0.1 * batch_features['aeration_integral']
            else:
                batch_features['net_energy'] = batch_features['heat_integral'] + batch_features['power_integral']
        
        # Metabolic quotients (ratios of rates)
        if 'sugar_mean' in batch_features and 'aeration_mean' in batch_features:
            if batch_features['aeration_mean'] > 0:
                batch_features['respiratory_quotient'] = batch_features['aeration_mean'] / batch_features['sugar_mean']
            else:
                batch_features['respiratory_quotient'] = 0
        
        if 'sugar_integral' in batch_features and 'aeration_integral' in batch_features:
            if batch_features['aeration_integral'] > 0:
                batch_features['integral_rq'] = batch_features['sugar_integral'] / batch_features['aeration_integral']
            else:
                batch_features['integral_rq'] = 0
        
        # Specific rates (per unit of something - use aeration as proxy for biomass)
        if 'aeration_mean' in batch_features and batch_features['aeration_mean'] > 0:
            if 'sugar_mean' in batch_features:
                batch_features['specific_sugar_uptake'] = batch_features['sugar_mean'] / batch_features['aeration_mean']
            if 'base_mean' in batch_features:
                batch_features['specific_base_addition'] = batch_features['base_mean'] / batch_features['aeration_mean']
        
        # Rate ratios (metabolic state indicators)
        if 'sugar_diff_mean' in batch_features and 'aeration_diff_mean' in batch_features:
            if batch_features['aeration_diff_mean'] != 0:
                batch_features['diff_rq'] = batch_features['sugar_diff_mean'] / batch_features['aeration_diff_mean']
            else:
                batch_features['diff_rq'] = 0
        
        # Productivity proxy (rate of change of key variables)
        for var in ['Sugar.feed.rate.Fs.L.h.', 'Aeration.rate.Fg.L.h.', 
                     'Agitator.RPM.RPM.RPM.', 'Heating.water.flow.rate.Fh.L.h.',
                     'Base.flow.rate.Fb.L.h.', 'Dumped.broth.flow.Fremoved.L.h.']:
            if var in process_vars:
                vals = group[var].values
                vals = np.nan_to_num(vals, nan=0.0)
                if len(vals) > 2:
                    # Second derivative (acceleration)
                    d2 = np.diff(vals, n=2)
                    if len(d2) > 0:
                        batch_features[f'{var}__acceleration_mean'] = np.mean(d2)
                        batch_features[f'{var}__acceleration_std'] = np.std(d2)
        
        # Window-specific features (early vs late)
        if 'window_pct' in group.columns:
            early_mask = group['window_pct'] <= 0.1
            late_mask = group['window_pct'] >= 0.2
            if early_mask.any() and late_mask.any():
                for var in ['Sugar.feed.rate.Fs.L.h.', 'Aeration.rate.Fg.L.h.', 
                             'Agitator.RPM.RPM.RPM.', 'Heating.water.flow.rate.Fh.L.h.',
                             'Base.flow.rate.Fb.L.h.']:
                    if var in process_vars:
                        early_vals = group.loc[early_mask, var].values
                        late_vals = group.loc[late_mask, var].values
                        if len(early_vals) > 0 and len(late_vals) > 0:
                            early_mean = np.mean(np.nan_to_num(early_vals, nan=0.0))
                            late_mean = np.mean(np.nan_to_num(late_vals, nan=0.0))
                            batch_features[f'{var}__early_late_ratio'] = early_mean / (late_mean + 1e-6)
                            batch_features[f'{var}__early_late_diff'] = early_mean - late_mean
        
        features_list.append(batch_features)
    
    features_df = pd.DataFrame(features_list)
    
    # Ensure batch_id is present
    if 'batch_id' not in features_df.columns:
        features_df['batch_id'] = df['batch_id'].iloc[0]
    
    # Handle remaining NaN/Inf values
    features_df = features_df.replace([np.inf, -np.inf], np.nan)
    
    # Limit to 80 features
    feature_cols = [c for c in features_df.columns if c != 'batch_id']
    if len(feature_cols) > 79:
        # Keep first 79 features (most physics-based)
        features_df = features_df[['batch_id'] + feature_cols[:79]]
    
    return features_df