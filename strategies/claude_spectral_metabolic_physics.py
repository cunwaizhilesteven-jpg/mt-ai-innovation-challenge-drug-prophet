# Name: spectral_metabolic_physics
# Hypothesis: Combine Raman spectral slopes with metabolic quotients and heat transfer physics to capture the underlying biological-physical coupling driving penicillin production.
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def extract_features(df):
    # Identify column groups
    process_cols = [c for c in df.columns if c not in SKIP + LEAKAGE + REFERENCE and not c.startswith('spc_')]
    raman_cols = [c for c in df.columns if c.startswith('spc_')]
    
    # Remove leakage and reference from process cols
    process_cols = [c for c in process_cols if c not in LEAKAGE and c not in REFERENCE]
    
    # Group by batch and window
    grouped = df.groupby(['batch_id', 'window_pct'])
    
    # Compute window-level features
    window_features = []
    for (batch, window), group in grouped:
        feat = {'batch_id': batch, 'window_pct': window}
        
        # Get time and key variables
        t = group['t_rel'].values if 't_rel' in group.columns else np.arange(len(group))
        
        # Process variable means
        for col in process_cols:
            if col in group.columns:
                vals = group[col].values
                vals = vals[~np.isnan(vals) & ~np.isinf(vals)]
                if len(vals) > 0:
                    feat[f'{col}__mean'] = np.mean(vals)
                else:
                    feat[f'{col}__mean'] = 0.0
        
        # Raman spectral features
        raman_vals = []
        for col in raman_cols:
            if col in group.columns:
                vals = group[col].values
                vals = vals[~np.isnan(vals) & ~np.isinf(vals)]
                if len(vals) > 0:
                    raman_vals.append(np.mean(vals))
                else:
                    raman_vals.append(0.0)
        
        if len(raman_vals) > 0:
            raman_arr = np.array(raman_vals)
            # Spectral slope (linear fit of PC indices vs intensities)
            x = np.arange(len(raman_arr))
            if np.std(x) > 0 and np.std(raman_arr) > 0:
                slope = np.polyfit(x, raman_arr, 1)[0]
                feat['raman_slope'] = slope
            else:
                feat['raman_slope'] = 0.0
            
            # Dominant PC ratio (PC1/PC2)
            if len(raman_arr) >= 2 and raman_arr[1] != 0:
                feat['raman_pc1_pc2_ratio'] = raman_arr[0] / abs(raman_arr[1])
            else:
                feat['raman_pc1_pc2_ratio'] = 0.0
            
            # Spectral curvature (second derivative estimate)
            if len(raman_arr) >= 3:
                curvature = raman_arr[2] - 2*raman_arr[1] + raman_arr[0]
                feat['raman_curvature'] = curvature
            else:
                feat['raman_curvature'] = 0.0
            
            # Spectral energy (sum of squares)
            feat['raman_energy'] = np.sum(raman_arr**2)
        
        # Heat transfer physics
        if 'Heating.water.flow.rate.Fh.L.h.' in group.columns:
            Fh = group['Heating.water.flow.rate.Fh.L.h.'].values
            Fh = Fh[~np.isnan(Fh) & ~np.isinf(Fh)]
        else:
            Fh = np.array([])
        
        if 'Cooling.water.flow.rate.Fc.L.h.' in group.columns:
            Fc = group['Cooling.water.flow.rate.Fc.L.h.'].values
            Fc = Fc[~np.isnan(Fc) & ~np.isinf(Fc)]
        else:
            Fc = np.array([])
        
        if 'Temperature.Temp.C.' in group.columns:
            T = group['Temperature.Temp.C.'].values
            T = T[~np.isnan(T) & ~np.isinf(T)]
        else:
            T = np.array([])
        
        # Net heat flow (heating - cooling)
        if len(Fh) > 0 and len(Fc) > 0:
            min_len = min(len(Fh), len(Fc))
            if min_len > 0:
                feat['heat_flow_net'] = np.mean(Fh[:min_len] - Fc[:min_len])
            else:
                feat['heat_flow_net'] = 0.0
        else:
            feat['heat_flow_net'] = 0.0
        
        # Temperature stability (std/mean)
        if len(T) > 0 and np.mean(T) != 0:
            feat['temp_stability'] = np.std(T) / abs(np.mean(T))
        else:
            feat['temp_stability'] = 0.0
        
        # Metabolic quotients
        if 'Base.flow.rate.Fb.L.h.' in group.columns:
            Fb = group['Base.flow.rate.Fb.L.h.'].values
            Fb = Fb[~np.isnan(Fb) & ~np.isinf(Fb)]
        else:
            Fb = np.array([])
        
        if 'Acid.flow.rate.Fa.L.h.' in group.columns:
            Fa = group['Acid.flow.rate.Fa.L.h.'].values
            Fa = Fa[~np.isnan(Fa) & ~np.isinf(Fa)]
        else:
            Fa = np.array([])
        
        if 'Dissolved.oxygen.concentration.DO2.mg.L.' in group.columns:
            DO = group['Dissolved.oxygen.concentration.DO2.mg.L.'].values
            DO = DO[~np.isnan(DO) & ~np.isinf(DO)]
        else:
            DO = np.array([])
        
        # Base-acid ratio (metabolic activity indicator)
        if len(Fb) > 0 and len(Fa) > 0:
            mean_b = np.mean(Fb) if len(Fb) > 0 else 0
            mean_a = np.mean(Fa) if len(Fa) > 0 else 1e-6
            feat['base_acid_ratio'] = mean_b / (abs(mean_a) + 1e-8)
        else:
            feat['base_acid_ratio'] = 0.0
        
        # DO utilization (higher consumption = more metabolic activity)
        if len(DO) > 0 and len(t) > 1:
            if np.std(t) > 0:
                do_slope = np.polyfit(t[:len(DO)], DO, 1)[0]
                feat['do_consumption_rate'] = abs(do_slope)
            else:
                feat['do_consumption_rate'] = 0.0
        else:
            feat['do_consumption_rate'] = 0.0
        
        # Agitation per DO (mixing efficiency)
        if 'Agitator.RPM.RPM.RPM.' in group.columns:
            rpm = group['Agitator.RPM.RPM.RPM.'].values
            rpm = rpm[~np.isnan(rpm) & ~np.isinf(rpm)]
        else:
            rpm = np.array([])
        
        if len(rpm) > 0 and len(DO) > 0:
            min_len = min(len(rpm), len(DO))
            if min_len > 0:
                feat['rpm_per_do'] = np.mean(rpm[:min_len]) / (np.mean(DO[:min_len]) + 1e-6)
            else:
                feat['rpm_per_do'] = 0.0
        else:
            feat['rpm_per_do'] = 0.0
        
        # Feed rates interaction
        if 'Carbon.source.feed.flow.rate.Fs.L.h.' in group.columns:
            Fs = group['Carbon.source.feed.flow.rate.Fs.L.h.'].values
            Fs = Fs[~np.isnan(Fs) & ~np.isinf(Fs)]
        else:
            Fs = np.array([])
        
        if len(Fs) > 0 and len(Fb) > 0:
            min_len = min(len(Fs), len(Fb))
            if min_len > 0:
                feat['feed_base_ratio'] = np.mean(Fs[:min_len]) / (np.mean(Fb[:min_len]) + 1e-6)
            else:
                feat['feed_base_ratio'] = 0.0
        else:
            feat['feed_base_ratio'] = 0.0
        
        window_features.append(feat)
    
    df_window = pd.DataFrame(window_features)
    
    # Pivot window-level features to batch-level
    batch_features_list = []
    for batch in df_window['batch_id'].unique():
        batch_data = df_window[df_window['batch_id'] == batch]
        feat = {'batch_id': batch}
        
        for col in df_window.columns:
            if col not in ['batch_id', 'window_pct']:
                # For each feature, create window-specific versions
                for w in [5, 10, 20, 35]:
                    w_data = batch_data[batch_data['window_pct'] == w]
                    if len(w_data) > 0:
                        val = w_data[col].values[0]
                        if not np.isnan(val) and not np.isinf(val):
                            feat[f'{col}_w{w}'] = val
                        else:
                            feat[f'{col}_w{w}'] = 0.0
                    else:
                        feat[f'{col}_w{w}'] = 0.0
                
                # Also compute cross-window trends
                vals = []
                for w in [5, 10, 20, 35]:
                    w_data = batch_data[batch_data['window_pct'] == w]
                    if len(w_data) > 0:
                        vals.append(w_data[col].values[0])
                    else:
                        vals.append(0.0)
                
                vals = np.array(vals)
                if len(vals) > 1 and not np.all(vals == 0):
                    x = np.array([5, 10, 20, 35])
                    if np.std(x) > 0 and np.std(vals) > 0:
                        trend = np.polyfit(x, vals, 1)[0]
                        feat[f'{col}_trend'] = trend
                    else:
                        feat[f'{col}_trend'] = 0.0
                    
                    # Early-late difference (window 35 - window 5)
                    feat[f'{col}_early_late_diff'] = vals[-1] - vals[0]
                    
                    # Maximum change
                    feat[f'{col}_max_change'] = np.max(np.abs(np.diff(vals))) if len(vals) > 1 else 0.0
                else:
                    feat[f'{col}_trend'] = 0.0
                    feat[f'{col}_early_late_diff'] = 0.0
                    feat[f'{col}_max_change'] = 0.0
        
        batch_features_list.append(feat)
    
    features = pd.DataFrame(batch_features_list)
    
    # Add control type encoding
    ctrl_info = df[['batch_id', 'control_type']].drop_duplicates()
    features = features.merge(ctrl_info, on='batch_id', how='left')
    
    # One-hot encode control type
    ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
    features = pd.concat([features, ctrl_dummies], axis=1)
    
    # Drop the original control_type column
    features = features.drop(columns=['control_type'])
    
    # Ensure sample_id is present
    sample_ids = df[['batch_id', 'sample_id']].drop_duplicates()
    features = features.merge(sample_ids, on='batch_id', how='left')
    
    # Reorder columns to put sample_id first
    cols = ['sample_id', 'batch_id'] + [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    features = features[cols]
    
    # Final NaN/Inf cleanup
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(0.0)
    
    # Limit to 80 features (excluding sample_id, batch_id)
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    if len(feature_cols) > 80:
        # Keep only the first 80 feature columns
        keep_cols = ['sample_id', 'batch_id'] + feature_cols[:80]
        features = features[keep_cols]
    
    return features