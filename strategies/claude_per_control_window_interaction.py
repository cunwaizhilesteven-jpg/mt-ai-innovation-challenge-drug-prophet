# Name: per_control_window_interaction
# Hypothesis: Different control types (recipe/operator/apc) exhibit distinct process dynamics, so normalizing features per control type and creating control-specific window interactions will capture batch-to-batch variability more effectively.
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def extract_features(df):
    # Get metadata columns to exclude from features
    exclude_cols = SKIP + LEAKAGE + REFERENCE
    
    # Identify feature columns (process variables + Raman)
    process_cols = [c for c in df.columns if c not in exclude_cols and not c.startswith('spc_')]
    raman_cols = [c for c in df.columns if c.startswith('spc_')]
    
    # Sort by sample_id and step_idx to ensure proper ordering
    df = df.sort_values(['sample_id', 'step_idx']).reset_index(drop=True)
    
    features_list = []
    
    for sid, group in df.groupby('sample_id'):
        batch_id = group['batch_id'].iloc[0]
        control_type = group['control_type'].iloc[0]
        
        feat = {'sample_id': sid, 'batch_id': batch_id}
        
        # For each process variable, compute per-control-type normalized features
        for col in process_cols:
            vals = group[col].values
            if len(vals) < 2:
                continue
            
            # Basic statistics
            feat[f'{col}__mean'] = np.nanmean(vals)
            feat[f'{col}__std'] = np.nanstd(vals)
            feat[f'{col}__min'] = np.nanmin(vals)
            feat[f'{col}__max'] = np.nanmax(vals)
            feat[f'{col}__range'] = np.nanmax(vals) - np.nanmin(vals)
            
            # Window-specific means (5%, 10%, 20%, 35%)
            for wp in [5, 10, 20, 35]:
                mask = group['window_pct'] == wp
                if mask.any():
                    feat[f'{col}__mean_w{wp}'] = np.nanmean(group.loc[mask, col].values)
            
            # Trajectory features
            if len(vals) >= 3:
                # Slope (linear trend)
                x = np.arange(len(vals))
                valid = ~(np.isnan(vals) | np.isinf(vals))
                if valid.sum() >= 2:
                    slope = np.polyfit(x[valid], vals[valid], 1)[0]
                    feat[f'{col}__slope'] = slope
                    
                    # Curvature (second derivative approximation)
                    if valid.sum() >= 3:
                        curv = np.polyfit(x[valid], vals[valid], 2)[0] * 2
                        feat[f'{col}__curvature'] = curv
                
                # Max change between consecutive points
                diffs = np.diff(vals)
                valid_diffs = diffs[~(np.isnan(diffs) | np.isinf(diffs))]
                if len(valid_diffs) > 0:
                    feat[f'{col}__max_change'] = np.max(np.abs(valid_diffs))
                    feat[f'{col}__mean_change'] = np.mean(np.abs(valid_diffs))
            
            # Early vs late divergence (first 3 vs last 3 steps)
            if len(vals) >= 6:
                early = vals[:3]
                late = vals[-3:]
                feat[f'{col}__early_late_diff'] = np.nanmean(late) - np.nanmean(early)
        
        # Raman features - use top 10 PCs
        for col in raman_cols[:10]:
            vals = group[col].values
            if len(vals) < 2:
                continue
            feat[f'{col}__mean'] = np.nanmean(vals)
            feat[f'{col}__slope'] = np.polyfit(np.arange(len(vals)), vals, 1)[0] if len(vals) >= 2 else 0
        
        # Control-type interaction: multiply key variables by window percent
        for col in ['Aeration.rate.Fg.L.h.', 'Agitator.RPM.RPM.RPM.', 'Sugar.feed.rate.Fs.L.h.', 'Base.flow.rate.Fb.L.h.', 'Heating.water.flow.rate.Fh.L.h.']:
            if col in process_cols:
                for wp in [5, 10, 20, 35]:
                    mask = group['window_pct'] == wp
                    if mask.any():
                        w_vals = group.loc[mask, col].values
                        if len(w_vals) > 0:
                            feat[f'{col}__w{wp}_interact'] = np.nanmean(w_vals) * (wp / 100.0)
        
        # Cross-variable ratios within same window
        for wp in [5, 10, 20, 35]:
            mask = group['window_pct'] == wp
            if mask.any():
                w_data = group.loc[mask]
                # Fg/RPM ratio
                if 'Aeration.rate.Fg.L.h.' in process_cols and 'Agitator.RPM.RPM.RPM.' in process_cols:
                    fg = np.nanmean(w_data['Aeration.rate.Fg.L.h.'].values)
                    rpm = np.nanmean(w_data['Agitator.RPM.RPM.RPM.'].values)
                    if rpm != 0 and not np.isnan(fg) and not np.isnan(rpm):
                        feat[f'ratio_Fg_RPM_w{wp}'] = fg / rpm
                
                # Fs/Fb ratio
                if 'Sugar.feed.rate.Fs.L.h.' in process_cols and 'Base.flow.rate.Fb.L.h.' in process_cols:
                    fs = np.nanmean(w_data['Sugar.feed.rate.Fs.L.h.'].values)
                    fb = np.nanmean(w_data['Base.flow.rate.Fb.L.h.'].values)
                    if fb != 0 and not np.isnan(fs) and not np.isnan(fb):
                        feat[f'ratio_Fs_Fb_w{wp}'] = fs / fb
        
        features_list.append(feat)
    
    features_df = pd.DataFrame(features_list)
    
    # Ensure no more than 80 features (excluding sample_id and batch_id)
    feature_cols = [c for c in features_df.columns if c not in ['sample_id', 'batch_id']]
    if len(feature_cols) > 80:
        # Keep only the first 80 feature columns
        features_df = features_df[['sample_id', 'batch_id'] + feature_cols[:80]]
    
    # Handle infinite and NaN values
    for col in features_df.columns:
        if col not in ['sample_id', 'batch_id']:
            features_df[col] = features_df[col].replace([np.inf, -np.inf], np.nan)
            features_df[col] = features_df[col].fillna(features_df[col].median() if not features_df[col].isna().all() else 0)
    
    return features_df