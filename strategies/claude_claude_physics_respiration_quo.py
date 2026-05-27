# Name: claude_physics_respiration_quotient_control
# Hypothesis: Respiration quotient dynamics and metabolic state transitions, normalized by control type, capture fermentation physiology better than raw time series

import pandas as pd
import numpy as np
from scipy import stats

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def extract_features(df):
    # Ensure required columns exist
    required = ['batch_id', 'control_type', 'window_pct', 'step_idx']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Required column {col} not found")
    
    # Define process variable groups
    substrate_vars = [c for c in df.columns if 'Substrate' in c or 'Glucose' in c or 'Sugar' in c or 'Sucrose' in c or 'Lactose' in c]
    biomass_vars = [c for c in df.columns if 'Biomass' in c or 'Cell' in c or 'OD' in c or 'Viable' in c]
    oxygen_vars = [c for c in df.columns if 'DO' in c or 'dO2' in c or 'O2' in c or 'Oxygen' in c]
    co2_vars = [c for c in df.columns if 'CO2' in c or 'CERT' in c or 'CER' in c or 'OUR' in c]
    ph_vars = [c for c in df.columns if 'pH' in c or 'ph' in c]
    temp_vars = [c for c in df.columns if 'Temp' in c or 'T_' in c or 'temperature' in c]
    feed_vars = [c for c in df.columns if 'Feed' in c or 'feed' in c or 'F_' in c or 'f_' in c]
    agitation_vars = [c for c in df.columns if 'Agitation' in c or 'RPM' in c or 'Stirrer' in c or 'rpm' in c]
    
    # Raman columns
    raman_cols = [c for c in df.columns if c.startswith('spc_')]
    
    # Find metabolic variables
    our_var = next((c for c in co2_vars if 'OUR' in c.upper()), None)
    cer_var = next((c for c in co2_vars if 'CER' in c.upper() or 'CERT' in c.upper()), None)
    do_var = next((c for c in oxygen_vars if 'DO' in c.upper() and 'dO2' not in c.upper()), None)
    ph_var = next((c for c in ph_vars), None)
    temp_var = next((c for c in temp_vars), None)
    biomass_var = next((c for c in biomass_vars), None)
    substrate_var = next((c for c in substrate_vars), None)
    
    # Get all numeric columns except excluded
    exclude = set(SKIP + LEAKAGE + REFERENCE + raman_cols + [c for c in df.columns if c.startswith('spc_')])
    process_vars = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    
    # Limit process vars to avoid explosion
    candidate_vars = process_vars[:40]
    
    # Group by batch and window
    grouped = df.groupby(['batch_id', 'control_type', 'window_pct'])
    
    features_list = []
    for (batch, ctrl, wpct), group in grouped:
        group = group.sort_values('step_idx').reset_index(drop=True)
        feat = {
            'batch_id': batch,
            'control_type': ctrl,
            'window_pct': wpct
        }
        
        n = len(group)
        if n < 3:
            continue
        
        # 1. Time-weighted averages (recent points weighted more)
        weights = np.linspace(0.5, 1.0, n)
        weights = weights / weights.sum()
        
        for var in candidate_vars[:25]:  # Limit to 25 process vars
            vals = group[var].values
            if np.all(np.isnan(vals)):
                continue
            # Fill NaN with interpolated values
            mask = np.isnan(vals)
            if mask.any():
                vals = np.interp(np.arange(n), np.arange(n)[~mask], vals[~mask])
            
            feat[f'wavg_{var}'] = np.average(vals, weights=weights)
            feat[f'std_{var}'] = np.nanstd(vals)
            feat[f'range_{var}'] = np.nanmax(vals) - np.nanmin(vals)
            feat[f'end_{var}'] = vals[-1]
            feat[f'slope_{var}'] = (vals[-1] - vals[0]) / max(n-1, 1)
        
        # 2. Metabolic quotients and ratios (physics-based)
        if our_var is not None and cer_var is not None:
            our_vals = group[our_var].values
            cer_vals = group[cer_var].values
            mask = ~(np.isnan(our_vals) | np.isnan(cer_vals) | (cer_vals == 0))
            if mask.any():
                rq = our_vals[mask] / cer_vals[mask]
                feat['RQ_mean'] = np.nanmean(rq)
                feat['RQ_std'] = np.nanstd(rq)
                feat['RQ_slope'] = (rq[-1] - rq[0]) / max(len(rq)-1, 1)
                feat['RQ_max'] = np.nanmax(rq)
                feat['RQ_min'] = np.nanmin(rq)
        
        if do_var is not None:
            do_vals = group[do_var].values
            mask = ~np.isnan(do_vals)
            if mask.any():
                feat['DO_min'] = np.nanmin(do_vals[mask])
                feat['DO_range'] = np.nanmax(do_vals[mask]) - np.nanmin(do_vals[mask])
                feat['DO_slope'] = (do_vals[mask][-1] - do_vals[mask][0]) / max(len(do_vals[mask])-1, 1)
        
        # 3. Raman spectral features (if available)
        if len(raman_cols) >= 10:
            raman_data = group[raman_cols].values
            # Mean spectrum
            mean_spec = np.nanmean(raman_data, axis=0)
            # Total intensity
            feat['Raman_total_intensity'] = np.nansum(mean_spec)
            # Spectral slope (linear regression on wavenumber index)
            x = np.arange(len(mean_spec))
            mask_spec = ~np.isnan(mean_spec)
            if mask_spec.sum() > 5:
                slope, intercept, r_val, p_val, std_err = stats.linregress(x[mask_spec], mean_spec[mask_spec])
                feat['Raman_spectral_slope'] = slope
                feat['Raman_spectral_r2'] = r_val**2
            # Spectral variance
            feat['Raman_spectral_var'] = np.nanvar(mean_spec)
            # Peak-to-peak
            feat['Raman_peak_to_peak'] = np.nanmax(mean_spec) - np.nanmin(mean_spec)
            
            # PCA-based features on Raman
            from sklearn.decomposition import PCA
            raman_clean = np.where(np.isnan(raman_data), 0, raman_data)
            if raman_clean.shape[1] > 10:
                pca = PCA(n_components=3, random_state=42)
                scores = pca.fit_transform(raman_clean.T)
                feat['Raman_PC1_score'] = scores[0, 0]
                feat['Raman_PC2_score'] = scores[0, 1]
                feat['Raman_PC3_score'] = scores[0, 2]
                feat['Raman_PC1_var'] = pca.explained_variance_ratio_[0]
        
        # 4. Control-type interaction features
        # Encode control type
        ctrl_map = {'recipe': 0, 'operator': 1, 'apc': 2}
        ctrl_encoded = ctrl_map.get(ctrl, -1)
        feat['ctrl_encoded'] = ctrl_encoded
        
        # 5. Window-specific features
        feat['window_pct_float'] = wpct / 100.0
        
        # Time series shape features
        if n >= 5:
            # Find inflection points (second derivative zero crossings)
            for var in candidate_vars[:10]:
                vals = group[var].values
                if np.all(np.isnan(vals)):
                    continue
                mask = ~np.isnan(vals)
                if mask.sum() < 5:
                    continue
                vals_clean = vals[mask]
                # First derivative
                d1 = np.diff(vals_clean)
                # Second derivative
                d2 = np.diff(d1)
                # Count zero crossings in d2 (inflection points)
                zero_crossings = np.where(np.diff(np.sign(d2)))[0]
                feat[f'inflections_{var}'] = len(zero_crossings)
                # Curvature at end
                if len(d2) >= 5:
                    feat[f'curvature_end_{var}'] = d2[-1]
        
        # 6. Ratio features (substrate/biomass, OUR/CER, etc.)
        if substrate_var is not None and biomass_var is not None:
            sub_vals = group[substrate_var].values
            bio_vals = group[biomass_var].values
            mask = ~(np.isnan(sub_vals) | np.isnan(bio_vals) | (bio_vals == 0))
            if mask.any():
                ratio = sub_vals[mask] / bio_vals[mask]
                feat['substrate_biomass_ratio_mean'] = np.nanmean(ratio)
                feat['substrate_biomass_ratio_slope'] = (ratio[-1] - ratio[0]) / max(len(ratio)-1, 1)
        
        if our_var is not None and do_var is not None:
            our_vals = group[our_var].values
            do_vals = group[do_var].values
            mask = ~(np.isnan(our_vals) | np.isnan(do_vals) | (do_vals == 0))
            if mask.any():
                ratio = our_vals[mask] / do_vals[mask]
                feat['OUR_DO_ratio_mean'] = np.nanmean(ratio)
                feat['OUR_DO_ratio_std'] = np.nanstd(ratio)
        
        # 7. Feed and agitation features (process control)
        if feed_vars:
            for fv in feed_vars[:3]:
                vals = group[fv].values
                if not np.all(np.isnan(vals)):
                    feat[f'feed_total_{fv}'] = np.nansum(vals)
                    feat[f'feed_rate_{fv}'] = np.nanmean(vals)
        
        if agitation_vars:
            for av in agitation_vars[:2]:
                vals = group[av].values
                if not np.all(np.isnan(vals)):
                    feat[f'agitation_mean_{av}'] = np.nanmean(vals)
                    feat[f'agitation_std_{av}'] = np.nanstd(vals)
        
        # 8. pH and temperature features
        if ph_var is not None:
            ph_vals = group[ph_var].values
            if not np.all(np.isnan(ph_vals)):
                feat['pH_mean'] = np.nanmean(ph_vals)
                feat['pH_std'] = np.nanstd(ph_vals)
                feat['pH_slope'] = (ph_vals[-1] - ph_vals[0]) / max(n-1, 1)
        
        if temp_var is not None:
            temp_vals = group[temp_var].values
            if not np.all(np.isnan(temp_vals)):
                feat['temp_mean'] = np.nanmean(temp_vals)
                feat['temp_std'] = np.nanstd(temp_vals)
        
        features_list.append(feat)
    
    if not features_list:
        return pd.DataFrame(columns=['batch_id'] + [f'feature_{i}' for i in range(79)])
    
    features_df = pd.DataFrame(features_list)
    
    # Handle NaN/Inf
    features_df = features_df.replace([np.inf, -np.inf], np.nan)
    numeric_cols = features_df.select_dtypes(include=[np.number]).columns
    features_df[numeric_cols] = features_df[numeric_cols].fillna(features_df[numeric_cols].median())
    
    # Feature count check
    feature_cols = [c for c in features_df.columns if c not in ['batch_id', 'control_type', 'window_pct']]
    if len(feature_cols) > 80:
        # Keep top 80 by variance
        variances = features_df[feature_cols].var()
        top_features = variances.nlargest(80).index.tolist()
        features_df = features_df[['batch_id'] + top_features]
    
    return features_df