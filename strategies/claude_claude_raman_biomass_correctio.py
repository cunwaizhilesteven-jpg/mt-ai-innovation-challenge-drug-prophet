# Name: claude_raman_biomass_correction
# Hypothesis: Raman spectra encode biomass and metabolic state, so correcting process variables by Raman-derived biomass proxies reveals true specific rates and metabolic efficiency
import pandas as pd
import numpy as np
from scipy import stats

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def extract_features(df):
    df = df.copy()
    # Identify column groups
    raman_cols = [c for c in df.columns if c.startswith('spc_')]
    process_vars = [c for c in df.columns if c not in SKIP + LEAKAGE + REFERENCE + raman_cols]
    # Exclude pure reference/timestamp columns
    process_vars = [c for c in process_vars if not c.startswith(('Time', 'Batch', 'Fault', 'X0', 'X1', 'X2'))]
    
    # Group by sample_id
    grouped = df.groupby('sample_id')
    
    rows = []
    for sid, group in grouped:
        batch_id = group['batch_id'].iloc[0]
        group = group.sort_values('t_rel')
        row = {'sample_id': sid, 'batch_id': batch_id}
        
        # --- Raman biomass proxy ---
        raman_data = group[raman_cols].values.astype(float)
        if raman_data.shape[0] > 1 and raman_data.shape[1] > 0:
            # First PC as biomass proxy (assumes dominant variance from biomass)
            raman_centered = raman_data - np.nanmean(raman_data, axis=0, keepdims=True)
            raman_centered = np.nan_to_num(raman_centered, nan=0.0)
            if np.any(np.std(raman_centered, axis=0) > 0):
                _, _, vh = np.linalg.svd(raman_centered, full_matrices=False)
                biomass_proxy = np.dot(raman_centered, vh[0, :])
                biomass_proxy = biomass_proxy - np.min(biomass_proxy) + 1e-6  # positive
            else:
                biomass_proxy = np.ones(raman_data.shape[0])
        else:
            biomass_proxy = np.ones(len(group))
        
        # --- Specific rates (per biomass unit) ---
        # Key process variables for metabolic rates
        rate_vars = ['Aeration.rate.Fg.L.h.', 'Sugar.feed.rate.Fs.L.h.', 
                     'Base.flow.rate.Fb.L.h.', 'Cold.water.flow.rate.Fc.L.h.',
                     'Heating.water.flow.rate.Fh.L.h.', 'Acid.flow.rate.Facid.L.h.',
                     'Water.for.injection.dilution.Fw.L.h.']
        
        for var in rate_vars:
            if var in group.columns:
                vals = group[var].values.astype(float)
                if len(vals) > 1:
                    # Specific rate (rate / biomass proxy)
                    spec_rate = vals / biomass_proxy
                    spec_rate = np.nan_to_num(spec_rate, nan=0.0, posinf=0.0, neginf=0.0)
                    row[f'{var}_spec_rate_mean'] = np.mean(spec_rate)
                    row[f'{var}_spec_rate_max'] = np.max(spec_rate)
                    row[f'{var}_spec_rate_trend'] = np.polyfit(np.arange(len(spec_rate)), spec_rate, 1)[0] if len(spec_rate) > 2 else 0.0
        
        # --- Metabolic quotients (ratio of specific rates) ---
        if 'Aeration.rate.Fg.L.h.' in group.columns and 'Sugar.feed.rate.Fs.L.h.' in group.columns:
            o2 = group['Aeration.rate.Fg.L.h.'].values.astype(float) / biomass_proxy
            sugar = group['Sugar.feed.rate.Fs.L.h.'].values.astype(float) / biomass_proxy
            o2 = np.nan_to_num(o2, nan=0.0, posinf=0.0, neginf=0.0)
            sugar = np.nan_to_num(sugar, nan=0.0, posinf=0.0, neginf=0.0)
            with np.errstate(divide='ignore', invalid='ignore'):
                o2_sugar_ratio = np.where(sugar > 1e-6, o2 / sugar, 0.0)
            row['o2_sugar_ratio_mean'] = np.mean(o2_sugar_ratio)
            row['o2_sugar_ratio_trend'] = np.polyfit(np.arange(len(o2_sugar_ratio)), o2_sugar_ratio, 1)[0] if len(o2_sugar_ratio) > 2 else 0.0
        
        if 'Base.flow.rate.Fb.L.h.' in group.columns and 'Sugar.feed.rate.Fs.L.h.' in group.columns:
            base = group['Base.flow.rate.Fb.L.h.'].values.astype(float) / biomass_proxy
            sugar = group['Sugar.feed.rate.Fs.L.h.'].values.astype(float) / biomass_proxy
            base = np.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0)
            sugar = np.nan_to_num(sugar, nan=0.0, posinf=0.0, neginf=0.0)
            with np.errstate(divide='ignore', invalid='ignore'):
                base_sugar_ratio = np.where(sugar > 1e-6, base / sugar, 0.0)
            row['base_sugar_ratio_mean'] = np.mean(base_sugar_ratio)
        
        # --- Heat balance (energy from metabolism) ---
        temp_vars = [v for v in process_vars if 'Temp' in v or 'temp' in v or 'T_' in v or 'T.' in v]
        flow_vars = [v for v in ['Cold.water.flow.rate.Fc.L.h.', 'Heating.water.flow.rate.Fh.L.h.'] if v in group.columns]
        if len(temp_vars) >= 1 and len(flow_vars) >= 1:
            for fv in flow_vars:
                flow = group[fv].values.astype(float)
                flow = np.nan_to_num(flow, nan=0.0, posinf=0.0, neginf=0.0)
                # Specific heat exchange (flow per biomass)
                spec_flow = flow / biomass_proxy
                spec_flow = np.nan_to_num(spec_flow, nan=0.0, posinf=0.0, neginf=0.0)
                row[f'{fv}_spec_flow_mean'] = np.mean(spec_flow)
                row[f'{fv}_spec_flow_trend'] = np.polyfit(np.arange(len(spec_flow)), spec_flow, 1)[0] if len(spec_flow) > 2 else 0.0
        
        # --- Raman spectral features (corrected for biomass) ---
        if raman_data.shape[0] > 1 and raman_data.shape[1] >= 3:
            # Normalize each spectrum by its sum (to remove concentration effects)
            spec_sums = np.sum(raman_data, axis=1, keepdims=True)
            spec_sums = np.where(spec_sums > 0, spec_sums, 1.0)
            raman_norm = raman_data / spec_sums
            
            # Spectral slope (first derivative of mean spectrum)
            mean_spec = np.nanmean(raman_norm, axis=0)
            mean_spec = np.nan_to_num(mean_spec, nan=0.0)
            if len(mean_spec) > 2:
                row['raman_slope'] = np.polyfit(np.arange(len(mean_spec)), mean_spec, 1)[0]
                row['raman_curvature'] = np.polyfit(np.arange(len(mean_spec)), mean_spec, 2)[0]
            
            # Ratio of early to late PCs (biomass to product)
            if raman_norm.shape[1] >= 5:
                pc1 = np.dot(raman_norm - np.nanmean(raman_norm, axis=0, keepdims=True), 
                            np.linalg.svd(raman_norm - np.nanmean(raman_norm, axis=0, keepdims=True), full_matrices=False)[2][0, :])
                pc2 = np.dot(raman_norm - np.nanmean(raman_norm, axis=0, keepdims=True),
                            np.linalg.svd(raman_norm - np.nanmean(raman_norm, axis=0, keepdims=True), full_matrices=False)[2][1, :])
                pc1 = np.nan_to_num(pc1, nan=0.0)
                pc2 = np.nan_to_num(pc2, nan=0.0)
                row['raman_pc1_pc2_ratio'] = np.mean(pc1) / (np.mean(np.abs(pc2)) + 1e-6)
                row['raman_pc1_trend'] = np.polyfit(np.arange(len(pc1)), pc1, 1)[0] if len(pc1) > 2 else 0.0
        
        # --- Time-window interaction with specific rates ---
        window_pcts = group['window_pct'].values
        if len(window_pcts) > 1:
            for var in rate_vars:
                if var in group.columns:
                    vals = group[var].values.astype(float)
                    spec_vals = vals / biomass_proxy
                    spec_vals = np.nan_to_num(spec_vals, nan=0.0, posinf=0.0, neginf=0.0)
                    # Early vs late window difference
                    mid = len(spec_vals) // 2
                    if mid > 0 and len(spec_vals) > 2:
                        row[f'{var}_early_late_spec_diff'] = np.mean(spec_vals[:mid]) - np.mean(spec_vals[mid:])
        
        rows.append(row)
    
    features = pd.DataFrame(rows)
    # Ensure no NaN or Inf
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(0.0)
    
    # Limit to 80 features (exclude sample_id, batch_id)
    current_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    if len(current_cols) > 80:
        # Keep only top 80 by variance
        variances = features[current_cols].var()
        top_cols = variances.nlargest(78).index.tolist()  # 78 + sample_id + batch_id = 80
        features = features[['sample_id', 'batch_id'] + top_cols]
    
    return features