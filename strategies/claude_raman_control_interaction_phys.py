# Name: raman_control_interaction_physics
# Hypothesis: Combine Raman spectral slopes with control-type interactions and metabolic quotients to capture regime-dependent process behavior
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']

LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']

REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def extract_features(df):
    # Identify columns
    spc_cols = [c for c in df.columns if c.startswith('spc_')]
    proc_cols = [c for c in df.columns if c not in SKIP + LEAKAGE + REFERENCE + spc_cols]
    
    # Group by batch and window
    grouped = df.groupby(['batch_id', 'window_pct'])
    
    features_list = []
    
    for (batch, wp), grp in grouped:
        row = {'batch_id': batch, 'window_pct': wp}
        
        # Process variable means
        for col in proc_cols:
            row[f'{col}__mean'] = grp[col].mean()
        
        # Process variable trends (last - first)
        for col in proc_cols:
            if len(grp) > 1:
                row[f'{col}__trend'] = grp[col].iloc[-1] - grp[col].iloc[0]
            else:
                row[f'{col}__trend'] = 0.0
        
        # Process variable max change
        for col in proc_cols:
            if len(grp) > 1:
                row[f'{col}__max_change'] = np.abs(grp[col].diff()).max()
            else:
                row[f'{col}__max_change'] = 0.0
        
        # Raman spectral features: mean spectrum and slope
        if spc_cols:
            mean_spectrum = grp[spc_cols].mean().values
            row['raman_mean_intensity'] = np.mean(mean_spectrum)
            row['raman_std_intensity'] = np.std(mean_spectrum)
            # Spectral slope (linear fit across wavenumbers)
            if len(mean_spectrum) > 1:
                x = np.arange(len(mean_spectrum))
                slope = np.polyfit(x, mean_spectrum, 1)[0]
                row['raman_spectral_slope'] = slope
            else:
                row['raman_spectral_slope'] = 0.0
            # First PC ratio
            if len(grp) > 1:
                spc_data = grp[spc_cols].values
                if spc_data.shape[0] > 1 and spc_data.shape[1] > 1:
                    from sklearn.decomposition import PCA
                    pca = PCA(n_components=min(3, spc_data.shape[0], spc_data.shape[1]))
                    pca.fit(spc_data)
                    row['raman_pc1_ratio'] = pca.explained_variance_ratio_[0]
                    if len(pca.explained_variance_ratio_) > 1:
                        row['raman_pc2_ratio'] = pca.explained_variance_ratio_[1]
                    else:
                        row['raman_pc2_ratio'] = 0.0
                else:
                    row['raman_pc1_ratio'] = 0.0
                    row['raman_pc2_ratio'] = 0.0
            else:
                row['raman_pc1_ratio'] = 0.0
                row['raman_pc2_ratio'] = 0.0
        
        # Metabolic quotients
        if 'CO2.off.gas.CO2....' in grp.columns and 'Aeration.rate.Fg.L.h.' in grp.columns:
            mean_co2 = grp['CO2.off.gas.CO2....'].mean()
            mean_aeration = grp['Aeration.rate.Fg.L.h.'].mean()
            row['cer'] = mean_co2 * mean_aeration
        if 'O2.off.gas.O2....' in grp.columns and 'Aeration.rate.Fg.L.h.' in grp.columns:
            mean_o2 = grp['O2.off.gas.O2....'].mean()
            mean_aeration = grp['Aeration.rate.Fg.L.h.'].mean()
            row['our'] = mean_o2 * mean_aeration
        
        # Heat-related physics
        if 'Heating.water.flow.rate.Fh.L.h.' in grp.columns and 'Temperature.T...C.' in grp.columns:
            row['heat_flow'] = grp['Heating.water.flow.rate.Fh.L.h.'].mean() * grp['Temperature.T...C.'].mean()
        
        # Early-late divergence for key process variables
        key_vars = ['Aeration.rate.Fg.L.h.', 'Agitator.RPM.RPM.RPM.', 'Sugar.feed.rate.Fs.L.h.', 
                     'Base.flow.rate.Fb.L.h.', 'Heating.water.flow.rate.Fh.L.h.']
        for kv in key_vars:
            if kv in grp.columns and len(grp) > 2:
                half_idx = len(grp) // 2
                early_mean = grp[kv].iloc[:half_idx].mean()
                late_mean = grp[kv].iloc[half_idx:].mean()
                row[f'{kv}__early_late_diff'] = late_mean - early_mean
        
        # Curvature approximation for key vars
        for kv in key_vars:
            if kv in grp.columns and len(grp) > 2:
                vals = grp[kv].values
                x = np.arange(len(vals))
                if len(vals) > 2:
                    coeffs = np.polyfit(x, vals, 2)
                    row[f'{kv}__curvature'] = coeffs[0]
                else:
                    row[f'{kv}__curvature'] = 0.0
        
        features_list.append(row)
    
    features_df = pd.DataFrame(features_list)
    
    # Pivot to wide format: one row per batch
    id_cols = ['batch_id']
    value_cols = [c for c in features_df.columns if c not in id_cols + ['window_pct']]
    
    wide_dfs = []
    for vc in value_cols:
        pivot = features_df.pivot_table(index='batch_id', columns='window_pct', values=vc)
        pivot.columns = [f'{vc}__w{int(c*100)}' for c in pivot.columns]
        wide_dfs.append(pivot)
    
    result = pd.concat(wide_dfs, axis=1).reset_index()
    
    # Add control type as one-hot
    ctrl_map = df.groupby('batch_id')['control_type'].first().to_dict()
    result['control_type'] = result['batch_id'].map(ctrl_map)
    result = pd.get_dummies(result, columns=['control_type'], prefix='ctrl')
    
    # Handle missing/inf values
    result = result.replace([np.inf, -np.inf], np.nan)
    result = result.fillna(0)
    
    # Ensure max 80 features (exclude batch_id)
    feature_cols = [c for c in result.columns if c != 'batch_id']
    if len(feature_cols) > 80:
        # Keep features with highest variance
        variances = result[feature_cols].var()
        top_features = variances.nlargest(79).index.tolist()
        result = result[['batch_id'] + top_features]
    
    return result