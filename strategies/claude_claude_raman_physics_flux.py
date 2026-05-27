# Name: claude_raman_physics_flux
# Hypothesis: Combining Raman spectral signatures with metabolic flux rates and process variable differentials across time windows captures nonlinear interactions between biomass state and reactor physics.
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def extract_features(df):
    # Avoid modifying original
    df = df.copy()
    
    # Identify Raman columns
    raman_cols = [c for c in df.columns if c.startswith('spc_')]
    
    # Identify process variables (exclude all special columns)
    exclude = set(SKIP + LEAKAGE + REFERENCE + raman_cols + ['Time..h.'])
    process_cols = [c for c in df.columns if c not in exclude]
    
    # Group by batch and window
    windows = [5, 10, 20, 35]
    window_map = {w: f'w{w}' for w in windows}
    
    # Aggregate per batch-window
    batch_groups = df.groupby(['batch_id', 'window_pct'])
    
    # Store features per batch
    feature_dict = {}
    
    for (batch_id, window_pct), group in batch_groups:
        if batch_id not in feature_dict:
            feature_dict[batch_id] = {}
        
        window_label = window_map.get(int(window_pct), f'w{int(window_pct)}')
        
        # Process variable means
        for col in process_cols:
            vals = group[col].dropna().values
            if len(vals) > 0:
                feature_dict[batch_id][f'{col}__mean_{window_label}'] = np.mean(vals)
        
        # Raman means and key ratios
        if len(raman_cols) > 0:
            raman_vals = group[raman_cols].dropna(axis=1, how='all')
            if not raman_vals.empty and raman_vals.shape[1] > 0:
                # First 10 PCs (most variance)
                for i, col in enumerate(raman_cols[:10]):
                    vals = raman_vals[col].dropna().values
                    if len(vals) > 0:
                        feature_dict[batch_id][f'{col}__mean_{window_label}'] = np.mean(vals)
                
                # PC1/PC2 ratio (metabolic state indicator)
                if len(raman_cols) >= 2:
                    pc1 = raman_vals[raman_cols[0]].dropna().values
                    pc2 = raman_vals[raman_cols[1]].dropna().values
                    if len(pc1) > 0 and len(pc2) > 0:
                        ratio = np.mean(pc1) / (np.mean(pc2) + 1e-10)
                        feature_dict[batch_id][f'pc1_pc2_ratio_{window_label}'] = ratio
                
                # Spectral slope (first derivative approx)
                if len(raman_cols) >= 3:
                    first_vals = raman_vals[raman_cols[0]].dropna().values
                    last_vals = raman_vals[raman_cols[-1]].dropna().values
                    if len(first_vals) > 0 and len(last_vals) > 0:
                        slope = (np.mean(last_vals) - np.mean(first_vals)) / (len(raman_cols) - 1)
                        feature_dict[batch_id][f'spectral_slope_{window_label}'] = slope
    
    # Now create inter-window features
    all_batches = list(feature_dict.keys())
    
    # For each batch, compute differentials between windows
    for batch_id in all_batches:
        batch_feats = feature_dict[batch_id]
        
        # Key process variables for flux calculations
        flux_vars = [
            'Aeration.rate.Fg.L.h.',
            'Agitator.RPM.RPM.RPM.',
            'Sugar.feed.rate.Fs.L.h.',
            'Base.flow.rate.Fb.L.h.',
            'Heating.water.flow.rate.Fh.L.h.',
            'Air.head.pressure.pressure.bar.',
            'Dumped.broth.flow.Fremoved.L.h.'
        ]
        
        # Window-to-window changes for flux variables
        for i, w1 in enumerate(windows):
            for j, w2 in enumerate(windows):
                if j > i:
                    w1_label = window_map[w1]
                    w2_label = window_map[w2]
                    for var in flux_vars:
                        key1 = f'{var}__mean_{w1_label}'
                        key2 = f'{var}__mean_{w2_label}'
                        if key1 in batch_feats and key2 in batch_feats:
                            diff = batch_feats[key2] - batch_feats[key1]
                            batch_feats[f'{var}__diff_{w1_label}_{w2_label}'] = diff
        
        # Metabolic flux proxy: sugar feed * aeration (oxygen availability interaction)
        for w in windows:
            w_label = window_map[w]
            sugar_key = f'Sugar.feed.rate.Fs.L.h.__mean_{w_label}'
            aeration_key = f'Aeration.rate.Fg.L.h.__mean_{w_label}'
            rpm_key = f'Agitator.RPM.RPM.RPM.__mean_{w_label}'
            
            if sugar_key in batch_feats and aeration_key in batch_feats:
                batch_feats[f'sugar_aeration_interaction_{w_label}'] = batch_feats[sugar_key] * batch_feats[aeration_key]
            
            if sugar_key in batch_feats and rpm_key in batch_feats:
                batch_feats[f'sugar_rpm_interaction_{w_label}'] = batch_feats[sugar_key] * batch_feats[rpm_key]
        
        # Heat removal efficiency: heating water flow * temperature differential (using base flow as proxy for cooling)
        for w in windows:
            w_label = window_map[w]
            heat_key = f'Heating.water.flow.rate.Fh.L.h.__mean_{w_label}'
            base_key = f'Base.flow.rate.Fb.L.h.__mean_{w_label}'
            if heat_key in batch_feats and base_key in batch_feats:
                batch_feats[f'heat_cool_balance_{w_label}'] = batch_feats[heat_key] / (batch_feats[base_key] + 1e-10)
        
        # Early vs late window ratios (w5 vs w35)
        for var in flux_vars:
            key5 = f'{var}__mean_w5'
            key35 = f'{var}__mean_w35'
            if key5 in batch_feats and key35 in batch_feats:
                batch_feats[f'{var}__early_late_ratio'] = batch_feats[key5] / (batch_feats[key35] + 1e-10)
        
        # Raman PC1 early-late ratio
        pc1_5 = f'{raman_cols[0]}__mean_w5' if raman_cols else None
        pc1_35 = f'{raman_cols[0]}__mean_w35' if raman_cols else None
        if pc1_5 in batch_feats and pc1_35 in batch_feats:
            batch_feats['pc1_early_late_ratio'] = batch_feats[pc1_5] / (batch_feats[pc1_35] + 1e-10)
        
        # Overall trend: sugar feed change from early to late (feeding strategy)
        sugar_5 = f'Sugar.feed.rate.Fs.L.h.__mean_w5'
        sugar_35 = f'Sugar.feed.rate.Fs.L.h.__mean_w35'
        if sugar_5 in batch_feats and sugar_35 in batch_feats:
            batch_feats['feeding_trend'] = batch_feats[sugar_35] - batch_feats[sugar_5]
        
        # Aeration trend
        aeration_5 = f'Aeration.rate.Fg.L.h.__mean_w5'
        aeration_35 = f'Aeration.rate.Fg.L.h.__mean_w35'
        if aeration_5 in batch_feats and aeration_35 in batch_feats:
            batch_feats['aeration_trend'] = batch_feats[aeration_35] - batch_feats[aeration_5]
    
    # Build final DataFrame
    records = []
    for batch_id in all_batches:
        row = {'batch_id': batch_id}
        row.update(feature_dict[batch_id])
        records.append(row)
    
    features = pd.DataFrame(records)
    
    # Handle missing/inf values
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median())
    features = features.fillna(0)
    
    # Ensure batch_id is first column
    cols = ['batch_id'] + [c for c in features.columns if c != 'batch_id']
    features = features[cols]
    
    # Limit to 80 features (batch_id + 79 features)
    if len(features.columns) > 80:
        # Keep batch_id and top 79 by variance
        numeric_cols = [c for c in features.columns if c != 'batch_id']
        variances = features[numeric_cols].var()
        top_cols = variances.nlargest(78).index.tolist()  # 78 + batch_id + 1 extra for safety
        features = features[['batch_id'] + top_cols[:78]]
    
    return features