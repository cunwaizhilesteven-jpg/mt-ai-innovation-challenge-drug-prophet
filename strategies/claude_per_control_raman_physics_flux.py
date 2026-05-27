# Name: per_control_raman_physics_flux
# Hypothesis: Normalizing process variables by control type and combining with Raman spectral slopes reveals batch-specific metabolic patterns that predict yield
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']
ALL_SKIP = SKIP + LEAKAGE + REFERENCE

def extract_features(df):
    # Remove leakage/reference columns
    cols_to_keep = [c for c in df.columns if c not in ALL_SKIP]
    df = df[cols_to_keep + ['batch_id', 'sample_id', 'control_type']].copy()
    
    # Identify Raman and process columns
    raman_cols = [c for c in df.columns if c.startswith('spc_')]
    process_cols = [c for c in df.columns if c not in raman_cols and c not in ['batch_id', 'sample_id', 'control_type']]
    
    # Encode control type
    le = LabelEncoder()
    df['control_encoded'] = le.fit_transform(df['control_type'].fillna('unknown'))
    
    # Group by sample_id
    grouped = df.groupby('sample_id')
    
    features_list = []
    
    for sample_id, group in grouped:
        batch_id = group['batch_id'].iloc[0]
        control = group['control_encoded'].iloc[0]
        
        # Sort by window_pct
        group = group.sort_values('window_pct')
        
        feat = {'sample_id': sample_id, 'batch_id': batch_id}
        
        # Per-control normalization of key process variables
        key_vars = ['Aeration.rate.Fg.L.h.', 'Agitator.RPM.RPM.RPM.', 
                    'Sugar.feed.rate.Fs.L.h.', 'Base.flow.rate.Fb.L.h.',
                    'Heating.water.flow.rate.Fh.L.h.', 'Air.head.pressure.pressure.bar.',
                    'Dumped.broth.flow.Fremoved.L.h.', 'Water.for.injection.dilution.Fw.L.h.',
                    'Substrate.conc...S.g.L.', 'Biomass.conc...X.g.L.',
                    'Dissolved.O2...O2....', 'pH.', 'Temperature.deg.C.',
                    'Volume.V.L.', 'CO2.gas.analysis.CCO2....',
                    'O2.gas.analysis.CO2....', 'Viscosity.cP.',
                    'Power.input.W.']
        
        # Filter to available columns
        key_vars_avail = [v for v in key_vars if v in group.columns]
        
        for var in key_vars_avail:
            vals = group[var].values
            if len(vals) < 2:
                continue
            
            # Normalize by control type mean (from whole dataset)
            control_mean = df[df['control_encoded'] == control][var].mean()
            control_std = df[df['control_encoded'] == control][var].std()
            if control_std > 0 and not np.isnan(control_std):
                norm_vals = (vals - control_mean) / control_std
            else:
                norm_vals = vals - control_mean
            
            # Trajectory features on normalized values
            feat[f'{var}_norm_start'] = norm_vals[0]
            feat[f'{var}_norm_end'] = norm_vals[-1]
            feat[f'{var}_norm_slope'] = np.polyfit(np.arange(len(norm_vals)), norm_vals, 1)[0]
            
            if len(norm_vals) >= 3:
                coeffs = np.polyfit(np.arange(len(norm_vals)), norm_vals, 2)
                feat[f'{var}_norm_curvature'] = coeffs[0]
        
        # Raman spectral features
        raman_avail = [c for c in raman_cols if c in group.columns]
        if len(raman_avail) >= 2:
            raman_matrix = group[raman_avail].values
            # Overall spectral slope (mean across all windows)
            wavenumbers = np.arange(len(raman_avail))
            spectral_slopes = []
            for row in raman_matrix:
                if np.all(np.isfinite(row)):
                    spectral_slopes.append(np.polyfit(wavenumbers, row, 1)[0])
            if len(spectral_slopes) > 0:
                feat['raman_spectral_slope_mean'] = np.mean(spectral_slopes)
                feat['raman_spectral_slope_std'] = np.std(spectral_slopes)
                if len(spectral_slopes) >= 2:
                    feat['raman_spectral_slope_trend'] = np.polyfit(np.arange(len(spectral_slopes)), spectral_slopes, 1)[0]
            
            # PC1 vs PC2 ratio (from first and last windows)
            if raman_matrix.shape[0] >= 2:
                first_raman = raman_matrix[0]
                last_raman = raman_matrix[-1]
                if np.all(np.isfinite(first_raman)) and np.all(np.isfinite(last_raman)):
                    # Use mean of first few and last few PCs as proxies
                    pc1_first = np.mean(first_raman[:5])
                    pc2_first = np.mean(first_raman[5:10])
                    pc1_last = np.mean(last_raman[:5])
                    pc2_last = np.mean(last_raman[5:10])
                    
                    if pc2_first != 0 and not np.isnan(pc2_first):
                        feat['raman_pc1_pc2_ratio_first'] = pc1_first / pc2_first
                    if pc2_last != 0 and not np.isnan(pc2_last):
                        feat['raman_pc1_pc2_ratio_last'] = pc1_last / pc2_last
                    
                    # Spectral change over time
                    feat['raman_pc1_change'] = pc1_last - pc1_first
                    feat['raman_pc2_change'] = pc2_last - pc2_first
        
        # Metabolic quotients (normalized by control)
        if 'Biomass.conc...X.g.L.' in group.columns and 'Sugar.feed.rate.Fs.L.h.' in group.columns:
            x_vals = group['Biomass.conc...X.g.L.'].values
            s_vals = group['Sugar.feed.rate.Fs.L.h.'].values
            if len(x_vals) >= 2 and np.all(np.isfinite(x_vals)) and np.all(np.isfinite(s_vals)):
                # Substrate uptake per biomass (approximate)
                if np.mean(x_vals) > 0:
                    feat['substrate_per_biomass_mean'] = np.mean(s_vals / (x_vals + 1e-6))
                    feat['substrate_per_biomass_trend'] = np.polyfit(np.arange(len(x_vals)), s_vals/(x_vals+1e-6), 1)[0]
        
        if 'CO2.gas.analysis.CCO2....' in group.columns and 'Biomass.conc...X.g.L.' in group.columns:
            co2_vals = group['CO2.gas.analysis.CCO2....'].values
            x_vals = group['Biomass.conc...X.g.L.'].values
            if len(co2_vals) >= 2 and np.all(np.isfinite(co2_vals)) and np.all(np.isfinite(x_vals)):
                if np.mean(x_vals) > 0:
                    feat['co2_per_biomass_mean'] = np.mean(co2_vals / (x_vals + 1e-6))
        
        # Heat-related features
        if 'Temperature.deg.C.' in group.columns:
            temp_vals = group['Temperature.deg.C.'].values
            if len(temp_vals) >= 2 and np.all(np.isfinite(temp_vals)):
                feat['temp_rise'] = temp_vals[-1] - temp_vals[0]
                feat['temp_max'] = np.max(temp_vals)
        
        if 'Heating.water.flow.rate.Fh.L.h.' in group.columns:
            fh_vals = group['Heating.water.flow.rate.Fh.L.h.'].values
            if len(fh_vals) >= 2 and np.all(np.isfinite(fh_vals)):
                feat['heating_flow_range'] = np.max(fh_vals) - np.min(fh_vals)
        
        # Oxygen transfer features
        if 'Dissolved.O2...O2....' in group.columns and 'Aeration.rate.Fg.L.h.' in group.columns:
            o2_vals = group['Dissolved.O2...O2....'].values
            aeration_vals = group['Aeration.rate.Fg.L.h.'].values
            if len(o2_vals) >= 2 and np.all(np.isfinite(o2_vals)) and np.all(np.isfinite(aeration_vals)):
                feat['o2_aeration_interaction'] = np.mean(o2_vals * aeration_vals)
        
        # Volume and dilution
        if 'Volume.V.L.' in group.columns:
            vol_vals = group['Volume.V.L.'].values
            if len(vol_vals) >= 2 and np.all(np.isfinite(vol_vals)):
                feat['volume_growth_rate'] = (vol_vals[-1] - vol_vals[0]) / len(vol_vals)
        
        # Viscosity features
        if 'Viscosity.cP.' in group.columns:
            visc_vals = group['Viscosity.cP.'].values
            if len(visc_vals) >= 2 and np.all(np.isfinite(visc_vals)):
                feat['viscosity_trend'] = np.polyfit(np.arange(len(visc_vals)), visc_vals, 1)[0]
        
        # pH stability
        if 'pH.' in group.columns:
            ph_vals = group['pH.'].values
            if len(ph_vals) >= 2 and np.all(np.isfinite(ph_vals)):
                feat['ph_std'] = np.std(ph_vals)
                feat['ph_range'] = np.max(ph_vals) - np.min(ph_vals)
        
        features_list.append(feat)
    
    features = pd.DataFrame(features_list)
    
    # Ensure we have at most 80 features (excluding sample_id and batch_id)
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    if len(feature_cols) > 78:
        # Keep only the first 78 feature columns
        features = features[['sample_id', 'batch_id'] + feature_cols[:78]]
    
    # Fill remaining NaN/Inf
    features = features.replace([np.inf, -np.inf], np.nan)
    numeric_cols = features.select_dtypes(include=[np.number]).columns
    features[numeric_cols] = features[numeric_cols].fillna(features[numeric_cols].mean())
    
    return features