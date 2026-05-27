# Name: claude_raman_spectral_phase_physics
# Hypothesis: Combine Raman spectral absorption features with phase-specific metabolic dynamics to capture nonlinear process states
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

Raman_cols = [c for c in df.columns if c.startswith('spc_')] if 'df' in dir() else []

def extract_features(df):
    # Prevent modifications
    df = df.copy()
    
    # Identify column types
    process_cols = [c for c in df.columns if not c.startswith('spc_') and c not in SKIP + LEAKAGE + REFERENCE]
    raman_cols = [c for c in df.columns if c.startswith('spc_')]
    
    # Group by sample_id
    groups = df.groupby('sample_id')
    
    features_list = []
    
    for sid, group in groups:
        batch_id = group['batch_id'].iloc[0]
        group = group.sort_values('window_pct')
        wp = group['window_pct'].values.astype(float)
        
        feat = {'sample_id': sid, 'batch_id': batch_id}
        
        # Process variables: extract phase-specific averages and ratios
        for var in process_cols[:25]:  # limit to most relevant process vars
            vals = group[var].values.astype(float)
            if len(vals) < 2:
                continue
            
            # Per-window averages
            for i, pct in enumerate([5, 10, 20, 35]):
                idx = np.argmin(np.abs(wp - pct/100))
                if idx < len(vals):
                    feat[f'{var}_w{pct}'] = vals[idx]
            
            # Phase ratios (growth phase vs production phase)
            early_idx = np.argmin(np.abs(wp - 0.05))
            late_idx = np.argmin(np.abs(wp - 0.35))
            if early_idx < len(vals) and late_idx < len(vals) and vals[early_idx] != 0:
                feat[f'{var}_late_early_ratio'] = vals[late_idx] / vals[early_idx]
            
            # Overall trend (linear fit)
            if len(vals) >= 2:
                coeffs = np.polyfit(wp, vals, 1)
                feat[f'{var}_trend'] = coeffs[0]
        
        # Raman spectral features: PC decomposition and spectral shape
        if len(raman_cols) > 0:
            raman_data = group[raman_cols].values.astype(float)
            if raman_data.shape[0] > 0 and raman_data.shape[1] > 0:
                # Mean spectrum across windows
                mean_spectrum = np.nanmean(raman_data, axis=0)
                
                # Spectral slope (linear fit of mean spectrum vs wavenumber index)
                x_axis = np.arange(len(mean_spectrum))
                if np.all(np.isfinite(mean_spectrum)):
                    slope_coeffs = np.polyfit(x_axis, mean_spectrum, 1)
                    feat['raman_slope'] = slope_coeffs[0]
                    feat['raman_intercept'] = slope_coeffs[1]
                    
                    # Spectral curvature (quadratic coefficient)
                    if len(mean_spectrum) > 3:
                        quad_coeffs = np.polyfit(x_axis, mean_spectrum, 2)
                        feat['raman_curvature'] = quad_coeffs[0]
                
                # Key Raman regions: average absorbance in low, mid, high regions
                n = len(mean_spectrum)
                if n >= 3:
                    low_third = mean_spectrum[:n//3]
                    mid_third = mean_spectrum[n//3:2*n//3]
                    high_third = mean_spectrum[2*n//3:]
                    feat['raman_low_avg'] = np.nanmean(low_third)
                    feat['raman_mid_avg'] = np.nanmean(mid_third)
                    feat['raman_high_avg'] = np.nanmean(high_third)
                    
                    # Ratios between regions
                    if feat['raman_low_avg'] != 0:
                        feat['raman_mid_low_ratio'] = feat['raman_mid_avg'] / feat['raman_low_avg']
                    if feat['raman_mid_avg'] != 0:
                        feat['raman_high_mid_ratio'] = feat['raman_high_avg'] / feat['raman_mid_avg']
                
                # Spectral variance (roughness)
                if np.all(np.isfinite(mean_spectrum)):
                    feat['raman_variance'] = np.nanvar(mean_spectrum)
                
                # Top 5 PC loadings from PCA decomposition
                from sklearn.decomposition import PCA
                try:
                    # Use only non-NaN rows
                    valid_rows = ~np.any(np.isnan(raman_data), axis=1)
                    if np.sum(valid_rows) >= 3:
                        pca = PCA(n_components=min(5, raman_data.shape[1], np.sum(valid_rows)))
                        pca_scores = pca.fit_transform(raman_data[valid_rows])
                        for i in range(pca.n_components_):
                            feat[f'raman_pc{i+1}_mean'] = np.nanmean(pca_scores[:, i])
                            feat[f'raman_pc{i+1}_std'] = np.nanstd(pca_scores[:, i])
                except:
                    pass
                
                # Spectral change between windows (first derivative wrt window_pct)
                if raman_data.shape[0] >= 2:
                    spectral_diff = raman_data[-1] - raman_data[0]
                    if np.all(np.isfinite(spectral_diff)):
                        feat['raman_spectral_change_norm'] = np.linalg.norm(spectral_diff)
                        feat['raman_spectral_change_max'] = np.max(np.abs(spectral_diff))
        
        # Interaction features: process variables with Raman spectral regions
        for proc_var in process_cols[:10]:
            proc_vals = group[proc_var].values.astype(float)
            if len(proc_vals) < 2:
                continue
            if 'raman_low_avg' in feat:
                # Interaction: process variable level * Raman absorption
                feat[f'{proc_var}_x_raman_low'] = np.nanmean(proc_vals) * feat['raman_low_avg']
                feat[f'{proc_var}_x_raman_mid'] = np.nanmean(proc_vals) * feat.get('raman_mid_avg', 0)
                # Interaction with spectral slope
                if 'raman_slope' in feat:
                    feat[f'{proc_var}_x_slope'] = np.nanmean(proc_vals) * feat['raman_slope']
        
        # Phase-specific metabolic indicators
        for var in ['Aeration.rate.Fg.L.h.', 'Agitator.RPM.RPM.RPM.', 'Sugar.feed.rate.Fs.L.h.']:
            if var in process_cols:
                vals = group[var].values.astype(float)
                if len(vals) >= 2:
                    # Growth phase (early) to production phase (late) change
                    early_val = vals[0] if len(vals) > 0 else np.nan
                    late_val = vals[-1] if len(vals) > 0 else np.nan
                    if not np.isnan(early_val) and not np.isnan(late_val) and early_val != 0:
                        feat[f'{var}_phase_ratio'] = late_val / early_val
        
        features_list.append(feat)
    
    features = pd.DataFrame(features_list)
    
    # Handle missing/Inf/NaN
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median(numeric_only=True))
    
    # Ensure no constant columns (drop if near-zero variance)
    numeric_cols = features.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if features[col].std() < 1e-10:
            features[col] = 0.0
    
    # Limit to 80 features (excluding sample_id, batch_id)
    id_cols = ['sample_id', 'batch_id']
    feature_cols = [c for c in features.columns if c not in id_cols]
    if len(feature_cols) > 80:
        # Keep top by variance
        variances = features[feature_cols].var()
        top_cols = variances.nlargest(78).index.tolist()
        features = features[id_cols + top_cols]
    
    return features