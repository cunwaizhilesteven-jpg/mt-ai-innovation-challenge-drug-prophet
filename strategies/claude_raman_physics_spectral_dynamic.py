# Name: raman_physics_spectral_dynamics
# Hypothesis: Raman spectral components encode metabolic state transitions that, when combined with physical process rates, reveal fermentation trajectory shapes predictive of final yield.
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def extract_features(df):
    # Identify columns
    excluded = set(SKIP + LEAKAGE + REFERENCE)
    process_cols = [c for c in df.columns if c not in excluded and not c.startswith('spc_') and c not in ['sample_id','batch_id']]
    raman_cols = [c for c in df.columns if c.startswith('spc_')]
    
    # Sort by batch and window
    df = df.sort_values(['batch_id', 'window_pct', 'step_idx']).reset_index(drop=True)
    
    features_list = []
    
    for batch_id, batch_df in df.groupby('batch_id'):
        batch_features = {'batch_id': batch_id}
        batch_df = batch_df.reset_index(drop=True)
        
        # Get windows
        windows = sorted(batch_df['window_pct'].unique())
        
        # Process variables per window
        for w in windows:
            w_df = batch_df[batch_df['window_pct'] == w]
            if len(w_df) == 0:
                continue
            
            # Raman stats per window
            for c in raman_cols:
                vals = w_df[c].values
                vals = vals[~np.isnan(vals) & ~np.isinf(vals)]
                if len(vals) > 0:
                    batch_features[f'{c}_mean_w{int(w*100)}'] = np.mean(vals)
                    batch_features[f'{c}_std_w{int(w*100)}'] = np.std(vals)
                    batch_features[f'{c}_min_w{int(w*100)}'] = np.min(vals)
                    batch_features[f'{c}_max_w{int(w*100)}'] = np.max(vals)
            
            # Process variable means and rates
            for c in process_cols:
                vals = w_df[c].values
                vals = vals[~np.isnan(vals) & ~np.isinf(vals)]
                if len(vals) > 0:
                    batch_features[f'{c}_mean_w{int(w*100)}'] = np.mean(vals)
                    if len(vals) >= 2:
                        batch_features[f'{c}_rate_w{int(w*100)}'] = (vals[-1] - vals[0]) / max(len(vals)-1, 1)
        
        # Window-to-window changes
        for i, w in enumerate(windows):
            if i == 0:
                continue
            w_prev = windows[i-1]
            for c in process_cols:
                key_prev = f'{c}_mean_w{int(w_prev*100)}'
                key_curr = f'{c}_mean_w{int(w*100)}'
                if key_prev in batch_features and key_curr in batch_features:
                    val_prev = batch_features[key_prev]
                    val_curr = batch_features[key_curr]
                    if abs(val_prev) > 1e-10:
                        batch_features[f'{c}_ratio_{int(w_prev*100)}to{int(w*100)}'] = val_curr / val_prev
        
        # Spectral slope (linear fit to first 10 PCs across windows)
        pc_cols = [c for c in raman_cols if c.startswith('spc_')][:10]
        if len(pc_cols) > 0 and len(windows) >= 2:
            for pc in pc_cols:
                means = []
                for w in windows:
                    key = f'{pc}_mean_w{int(w*100)}'
                    if key in batch_features:
                        means.append(batch_features[key])
                if len(means) >= 2:
                    x = np.arange(len(means))
                    y = np.array(means)
                    if np.std(y) > 1e-10:
                        slope, _ = np.polyfit(x, y, 1)
                        batch_features[f'{pc}_slope'] = slope
        
        # Physics-based: metabolic heat proxy (agitator power * aeration)
        for w in windows:
            key_agit = f'Agitator.RPM.RPM.RPM.__mean_w{int(w*100)}'
            key_aer = f'Aeration.rate.Fg.L.h.__mean_w{int(w*100)}'
            if key_agit in batch_features and key_aer in batch_features:
                batch_features[f'heat_proxy_w{int(w*100)}'] = batch_features[key_agit] * batch_features[key_aer] / 1000.0
        
        # Early-late divergence for key variables
        if len(windows) >= 2:
            w_early = windows[0]
            w_late = windows[-1]
            for c in ['Agitator.RPM.RPM.RPM.', 'Aeration.rate.Fg.L.h.', 'Sugar.feed.rate.Fs.L.h.', 'Base.flow.rate.Fb.L.h.', 'Air.head.pressure.pressure.bar.', 'Heating.water.flow.rate.Fh.L.h.']:
                key_early = f'{c}mean_w{int(w_early*100)}'
                key_late = f'{c}mean_w{int(w_late*100)}'
                if key_early in batch_features and key_late in batch_features:
                    batch_features[f'{c}divergence'] = batch_features[key_late] - batch_features[key_early]
        
        features_list.append(batch_features)
    
    features = pd.DataFrame(features_list)
    
    # Fill remaining NaN/Inf with median of non-null values
    for col in features.columns:
        if col == 'batch_id':
            continue
        vals = features[col].values
        mask = ~np.isnan(vals) & ~np.isinf(vals)
        if mask.sum() > 0:
            median_val = np.median(vals[mask])
            features[col] = np.where(~np.isnan(vals) & ~np.isinf(vals), vals, median_val)
        else:
            features[col] = 0.0
    
    # Drop constant columns
    for col in features.columns:
        if col == 'batch_id':
            continue
        if features[col].std() < 1e-10:
            features.drop(columns=[col], inplace=True)
    
    # Ensure max 80 features (excluding batch_id)
    feature_cols = [c for c in features.columns if c != 'batch_id']
    if len(feature_cols) > 79:
        # Keep top 79 by variance
        variances = features[feature_cols].var()
        top_cols = variances.nlargest(79).index.tolist()
        features = features[['batch_id'] + top_cols]
    
    return features