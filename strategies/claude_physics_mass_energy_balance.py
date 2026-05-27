# Name: physics_mass_energy_balance
# Hypothesis: By computing heat generation rates, oxygen uptake rates, and sugar-to-penicillin conversion efficiencies from the raw process variables, we can capture the underlying metabolic state of the fermentation.
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def extract_features(df):
    # Copy to avoid modifying original
    data = df.copy()
    
    # Identify variable groups
    process_cols = [c for c in data.columns if not c.startswith('spc_') and c not in SKIP + LEAKAGE + REFERENCE]
    raman_cols = [c for c in data.columns if c.startswith('spc_')]
    
    # Group by sample
    features_list = []
    
    for sample_id, group in data.groupby('sample_id'):
        batch_id = group['batch_id'].iloc[0]
        group = group.sort_values('step_idx')
        
        feat = {'sample_id': sample_id, 'batch_id': batch_id}
        
        # Get process variables (first window for stable values)
        first = group.iloc[0]
        last = group.iloc[-1]
        
        # --- Mass balance features ---
        # Sugar feed rate (Fs) - main carbon source
        fs_vals = group['Sugar.feed.rate.Fs.L.h.'].values
        feat['fs_mean'] = np.nanmean(fs_vals)
        feat['fs_final'] = fs_vals[-1] if len(fs_vals) > 0 else np.nan
        feat['fs_trend'] = np.polyfit(np.arange(len(fs_vals)), fs_vals, 1)[0] if len(fs_vals) > 1 else 0
        
        # Base flow rate (Fb) - pH control, correlates with acid production
        fb_vals = group['Base.flow.rate.Fb.L.h.'].values
        feat['fb_mean'] = np.nanmean(fb_vals)
        feat['fb_trend'] = np.polyfit(np.arange(len(fb_vals)), fb_vals, 1)[0] if len(fb_vals) > 1 else 0
        
        # Aeration rate (Fg) - oxygen supply
        fg_vals = group['Aeration.rate.Fg.L.h.'].values
        feat['fg_mean'] = np.nanmean(fg_vals)
        feat['fg_trend'] = np.polyfit(np.arange(len(fg_vals)), fg_vals, 1)[0] if len(fg_vals) > 1 else 0
        
        # Heating water flow (Fh) - heat removal
        fh_vals = group['Heating.water.flow.rate.Fh.L.h.'].values
        feat['fh_mean'] = np.nanmean(fh_vals)
        feat['fh_final'] = fh_vals[-1] if len(fh_vals) > 0 else np.nan
        
        # Dumped broth flow
        fremoved_vals = group['Dumped.broth.flow.Fremoved.L.h.'].values
        feat['fremoved_mean'] = np.nanmean(fremoved_vals)
        feat['fremoved_flag'] = np.nanmax(fremoved_vals) > 0.1
        
        # --- Heat balance physics ---
        # Temperature and cooling
        temp_vals = group['Temperature.T.'].values
        feat['temp_mean'] = np.nanmean(temp_vals)
        feat['temp_range'] = np.nanmax(temp_vals) - np.nanmin(temp_vals)
        
        # Heat generation proxy: Fh * (T_out - T_in) but T_in/out not available
        # Use Fh * temp as rough proxy for heat removal
        feat['heat_removal_proxy'] = feat['fh_mean'] * feat['temp_mean']
        feat['heat_removal_change'] = fh_vals[-1] * temp_vals[-1] - fh_vals[0] * temp_vals[0] if len(fh_vals) > 0 and len(temp_vals) > 0 else 0
        
        # --- Oxygen transfer physics ---
        # DO should be maintained; low DO means high metabolic activity
        do_vals = group['Dissolved.Oxygen.DO.'].values
        feat['do_mean'] = np.nanmean(do_vals)
        feat['do_min'] = np.nanmin(do_vals)
        feat['do_trend'] = np.polyfit(np.arange(len(do_vals)), do_vals, 1)[0] if len(do_vals) > 1 else 0
        
        # Oxygen transfer rate proxy: KLa * (C* - C) * V
        # Using agitator RPM * aeration * DO deficit as proxy
        rpm_vals = group['Agitator.RPM.RPM.RPM.'].values
        feat['otr_proxy_mean'] = np.nanmean(rpm_vals * fg_vals * (1 - do_vals/100))
        feat['otr_proxy_trend'] = np.polyfit(np.arange(len(rpm_vals)), rpm_vals * fg_vals * (1 - do_vals/100), 1)[0] if len(rpm_vals) > 1 else 0
        
        # --- Metabolic efficiency features ---
        # Sugar-to-penicillin efficiency proxy: Fs / (DO deficit * RPM)
        # High sugar with low DO and high RPM = high metabolic activity
        with np.errstate(divide='ignore', invalid='ignore'):
            efficiency = fs_vals / (fg_vals * rpm_vals + 0.001)
            efficiency = np.where(np.isfinite(efficiency), efficiency, 0)
        feat['sugar_efficiency_mean'] = np.nanmean(efficiency)
        feat['sugar_efficiency_trend'] = np.polyfit(np.arange(len(efficiency)), efficiency, 1)[0] if len(efficiency) > 1 else 0
        
        # --- pH and acid/base features ---
        ph_vals = group['pH.pH.'].values
        feat['ph_mean'] = np.nanmean(ph_vals)
        feat['ph_range'] = np.nanmax(ph_vals) - np.nanmin(ph_vals)
        feat['ph_volatility'] = np.nanstd(ph_vals)
        
        # Base addition per pH unit deviation - buffering capacity
        ph_deviation = np.abs(ph_vals - 6.5)  # typical setpoint
        buffer_ratio = fb_vals / (ph_deviation + 0.01)
        buffer_ratio = np.where(np.isfinite(buffer_ratio), buffer_ratio, 0)
        feat['buffer_need_mean'] = np.nanmean(buffer_ratio)
        feat['buffer_need_trend'] = np.polyfit(np.arange(len(buffer_ratio)), buffer_ratio, 1)[0] if len(buffer_ratio) > 1 else 0
        
        # --- Pressure and volume features ---
        press_vals = group['Air.head.pressure.pressure.bar.'].values
        feat['pressure_mean'] = np.nanmean(press_vals)
        feat['pressure_trend'] = np.polyfit(np.arange(len(press_vals)), press_vals, 1)[0] if len(press_vals) > 1 else 0
        
        # Volume change indicators
        vol_vals = group['Volume.V.L.'].values
        feat['volume_mean'] = np.nanmean(vol_vals)
        feat['volume_trend'] = np.polyfit(np.arange(len(vol_vals)), vol_vals, 1)[0] if len(vol_vals) > 1 else 0
        
        # --- Raman spectral features (process-relevant) ---
        # Average spectrum, dominant PC pattern
        if len(raman_cols) > 0:
            raman_data = group[raman_cols].values
            # Mean spectrum
            mean_spec = np.nanmean(raman_data, axis=0)
            # Spectral variance (metabolic activity indicator)
            spec_var = np.nanvar(raman_data, axis=0)
            feat['raman_mean_intensity'] = np.nanmean(mean_spec)
            feat['raman_max_intensity'] = np.nanmax(mean_spec)
            feat['raman_total_variance'] = np.nansum(spec_var)
            
            # Ratio of early to late PCs (metabolic shift indicator)
            if len(mean_spec) >= 10:
                feat['raman_pc1_ratio'] = mean_spec[0] / (mean_spec[1] + 0.001)
                feat['raman_first3_sum'] = np.nansum(mean_spec[:3])
                feat['raman_last3_sum'] = np.nansum(mean_spec[-3:])
                feat['raman_pc_skew'] = np.nansum(mean_spec[:5]) / (np.nansum(mean_spec[-5:]) + 0.001)
            
            # Spectral slope (indicates chemical changes)
            if len(mean_spec) > 5:
                x = np.arange(len(mean_spec))
                slope = np.polyfit(x, mean_spec, 1)[0]
                feat['raman_spectral_slope'] = slope
                # Curvature
                curv = np.polyfit(x, mean_spec, 2)[2]
                feat['raman_spectral_curvature'] = curv
        
        # --- Interaction features (multiply key signals) ---
        # Agitation * aeration = gas-liquid mass transfer
        feat['kla_proxy'] = feat['rpm_mean'] if 'rpm_mean' in feat else np.nanmean(rpm_vals) * feat['fg_mean'] if 'fg_mean' in feat else 0
        # Actually compute properly
        feat['kla_proxy'] = np.nanmean(rpm_vals) * feat.get('fg_mean', 0)
        
        # Base flow * pH deviation = metabolic acid production
        feat['acid_production_proxy'] = feat['fb_mean'] * feat.get('ph_range', 0)
        
        # Temperature * cooling flow = heat generation
        feat['metabolic_heat'] = feat['temp_mean'] * feat.get('fh_mean', 0)
        
        # --- Window-specific features (early vs late) ---
        n = len(group)
        if n >= 4:
            early = group.iloc[:n//2]
            late = group.iloc[n//2:]
            
            # Early vs late aeration
            feat['fg_early_late_diff'] = early['Aeration.rate.Fg.L.h.'].mean() - late['Aeration.rate.Fg.L.h.'].mean()
            
            # Early vs late DO (should drop if metabolism active)
            feat['do_early_late_diff'] = early['Dissolved.Oxygen.DO.'].mean() - late['Dissolved.Oxygen.DO.'].mean()
            
            # Early vs late RPM
            feat['rpm_early_late_diff'] = early['Agitator.RPM.RPM.RPM.'].mean() - late['Agitator.RPM.RPM.RPM.'].mean()
            
            # Early vs late sugar feed
            feat['fs_early_late_diff'] = early['Sugar.feed.rate.Fs.L.h.'].mean() - late['Sugar.feed.rate.Fs.L.h.'].mean()
        
        # --- Stability/volatility features ---
        for col in ['Temperature.T.', 'pH.pH.', 'Dissolved.Oxygen.DO.', 'Air.head.pressure.pressure.bar.']:
            if col in group.columns:
                vals = group[col].values
                feat[f'{col}_std'] = np.nanstd(vals)
                # Max absolute change between consecutive steps
                diffs = np.diff(vals)
                feat[f'{col}_max_delta'] = np.nanmax(np.abs(diffs)) if len(diffs) > 0 else 0
        
        features_list.append(feat)
    
    features = pd.DataFrame(features_list)
    
    # Handle missing/inf values
    features = features.replace([np.inf, -np.inf], np.nan)
    numeric_cols = features.select_dtypes(include=[np.number]).columns
    features[numeric_cols] = features[numeric_cols].fillna(features[numeric_cols].median())
    
    # Ensure we don't exceed 80 features (excluding sample_id and batch_id)
    # If we have more, keep top 78 by variance
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    if len(feature_cols) > 78:
        variances = features[feature_cols].var().sort_values(ascending=False)
        keep_cols = variances.head(78).index.tolist()
        features = features[['sample_id', 'batch_id'] + keep_cols]
    
    return features