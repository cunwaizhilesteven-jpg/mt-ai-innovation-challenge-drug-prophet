# Name: claude_raman_spectral_derivative_curvature
# Hypothesis: Raman spectral derivatives and curvature patterns capture subtle biochemical shifts that precede final penicillin yield
import pandas as pd
import numpy as np
from scipy.signal import savgol_filter

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def extract_features(df):
    # Identify Raman columns
    raman_cols = [c for c in df.columns if c.startswith('spc_')]
    process_cols = [c for c in df.columns if c not in SKIP + LEAKAGE + REFERENCE + raman_cols + ['sample_id', 'batch_id']]
    
    features_list = []
    
    for sample_id, group in df.groupby('sample_id'):
        group = group.sort_values('step_idx')
        batch_id = group['batch_id'].iloc[0]
        batch_feats = {'sample_id': sample_id, 'batch_id': batch_id}
        
        # Process variables: mean per window and global trends
        for col in process_cols:
            vals = group[col].values.astype(float)
            if len(vals) > 0 and np.all(np.isfinite(vals)):
                # Mean per window
                for i, (_, row) in enumerate(group.iterrows()):
                    feat_name = f'{col}__mean_w{int(row["window_pct"]*100)}'
                    if feat_name not in batch_feats:
                        batch_feats[feat_name] = row[col] if np.isfinite(row[col]) else 0.0
                
                # Global trend (slope over windows)
                if len(vals) >= 2:
                    slope = (vals[-1] - vals[0]) / max(len(vals)-1, 1)
                    batch_feats[f'{col}__global_slope'] = slope if np.isfinite(slope) else 0.0
                
                # Curvature (second difference)
                if len(vals) >= 3:
                    curvature = vals[2] - 2*vals[1] + vals[0]
                    batch_feats[f'{col}__curvature'] = curvature if np.isfinite(curvature) else 0.0
        
        # Raman spectral features - use all windows to compute derivatives
        if len(raman_cols) > 0:
            # Smooth each Raman spectrum using Savitzky-Golay
            raman_matrix = group[raman_cols].values.astype(float)
            if raman_matrix.shape[0] > 0 and np.all(np.isfinite(raman_matrix)):
                # First derivative (spectral slope)
                if raman_matrix.shape[1] >= 3:
                    try:
                        smoothed = savgol_filter(raman_matrix, window_length=5, polyorder=2, axis=1)
                        first_deriv = np.gradient(smoothed, axis=1)
                        second_deriv = np.gradient(first_deriv, axis=1)
                        
                        # Mean first derivative per window
                        for i, (_, row) in enumerate(group.iterrows()):
                            batch_feats[f'raman_first_deriv_mean_w{int(row["window_pct"]*100)}'] = float(np.mean(first_deriv[i]))
                            batch_feats[f'raman_second_deriv_mean_w{int(row["window_pct"]*100)}'] = float(np.mean(second_deriv[i]))
                        
                        # Global trend of mean first derivative
                        if len(first_deriv) >= 2:
                            mean_derivs = np.mean(first_deriv, axis=1)
                            slope = (mean_derivs[-1] - mean_derivs[0]) / max(len(mean_derivs)-1, 1)
                            batch_feats['raman_first_deriv_slope'] = float(slope) if np.isfinite(slope) else 0.0
                        
                        # Spectral curvature (mean second derivative over all windows)
                        all_second = np.mean(second_deriv, axis=1)
                        batch_feats['raman_curvature_mean'] = float(np.mean(all_second)) if np.isfinite(np.mean(all_second)) else 0.0
                        
                        # PC-like features: variance explained by first few spectral components
                        # Use SVD on transposed matrix (spectra as rows, wavelengths as columns)
                        from scipy import linalg
                        U, S, Vt = linalg.svd(raman_matrix - np.mean(raman_matrix, axis=0), full_matrices=False)
                        cum_var = np.cumsum(S**2) / np.sum(S**2)
                        batch_feats['raman_pc1_var'] = float(cum_var[0]) if len(cum_var) > 0 else 0.0
                        batch_feats['raman_pc2_var'] = float(cum_var[1]) if len(cum_var) > 1 else 0.0
                        batch_feats['raman_pc3_var'] = float(cum_var[2]) if len(cum_var) > 2 else 0.0
                        
                        # Ratio of PC1 to PC2 (spectral complexity)
                        if len(S) > 1 and S[1] > 0:
                            batch_feats['raman_pc1_pc2_ratio'] = float(S[0] / S[1]) if np.isfinite(S[0]/S[1]) else 0.0
                    except:
                        pass
                
                # Mean Raman intensity per window (overall spectral energy)
                for i, (_, row) in enumerate(group.iterrows()):
                    batch_feats[f'raman_mean_intensity_w{int(row["window_pct"]*100)}'] = float(np.mean(raman_matrix[i]))
        
        features_list.append(batch_feats)
    
    features = pd.DataFrame(features_list)
    
    # Handle NaN and Inf robustly
    features = features.replace([np.inf, -np.inf], np.nan)
    numeric_cols = features.select_dtypes(include=[np.number]).columns
    features[numeric_cols] = features[numeric_cols].fillna(features[numeric_cols].median())
    
    # Ensure we don't exceed 80 features (excluding sample_id and batch_id)
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    if len(feature_cols) > 80:
        # Keep only the first 80 feature columns
        features = features[['sample_id', 'batch_id'] + feature_cols[:80]]
    
    return features