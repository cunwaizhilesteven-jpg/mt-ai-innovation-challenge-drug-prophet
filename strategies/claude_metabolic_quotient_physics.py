# Name: metabolic_quotient_physics
# Hypothesis: Metabolic quotients (oxygen uptake, CO2 production per substrate) and heat/mass balance ratios capture the biological state of the fermentation better than raw variables
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']
Raman_columns = [col for col in pd.read_csv('train.csv', nrows=0).columns if col.startswith('spc_')] if False else []

def extract_features(df):
    # Identify variable groups
    proc_vars = [c for c in df.columns if c not in SKIP + LEAKAGE + REFERENCE + Raman_columns + ['Time..h']]
    
    # Ensure numeric
    for c in df.select_dtypes(exclude=[np.number]).columns:
        if c not in SKIP + LEAKAGE + REFERENCE:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    
    # Group by sample_id and window_pct
    features_list = []
    grouped = df.groupby('sample_id')
    
    for sid, group in grouped:
        batch_id = group['batch_id'].iloc[0]
        row = {'sample_id': sid, 'batch_id': batch_id}
        
        # Get window percentages present
        windows = sorted(group['window_pct'].unique())
        
        # For each process variable, compute physics-based features across windows
        for var in ['Aeration.rate.Fg.L.h.', 'Sugar.feed.rate.Fs.L.h.', 
                     'Base.flow.rate.Fb.L.h.', 'Heating.water.flow.rate.Fh.L.h.',
                     'Agitator.RPM.RPM.RPM.', 'Air.head.pressure.pressure.bar.',
                     'Dumped.broth.flow.Fremoved.L.h.', 'Water.for.injection.dilution.Fw.L.h.']:
            if var not in group.columns:
                continue
            # Get per-window means
            win_means = group.groupby('window_pct')[var].mean()
            for w in [5, 10, 20, 35]:
                if w in win_means.index:
                    row[f'{var}_mean_w{w}'] = win_means[w]
            
            # Metabolic quotient: aeration rate / sugar feed rate (respiration efficiency)
            sugar_var = 'Sugar.feed.rate.Fs.L.h.'
            if var == 'Aeration.rate.Fg.L.h.' and sugar_var in group.columns:
                aer_means = group.groupby('window_pct')['Aeration.rate.Fg.L.h.'].mean()
                sug_means = group.groupby('window_pct')[sugar_var].mean()
                for w in windows:
                    if w in aer_means.index and w in sug_means.index and sug_means[w] > 0:
                        row[f'O2_per_sugar_w{w}'] = aer_means[w] / (sug_means[w] + 1e-8)
            
            # Heat transfer efficiency: heating water flow / temperature gradient
            if var == 'Heating.water.flow.rate.Fh.L.h.':
                temp_var = 'Temperature.T...C.'
                if temp_var in group.columns:
                    heat_means = group.groupby('window_pct')[var].mean()
                    temp_means = group.groupby('window_pct')[temp_var].mean()
                    for w in windows:
                        if w in heat_means.index and w in temp_means.index:
                            row[f'Heat_per_degC_w{w}'] = heat_means[w] / (temp_means[w] + 1e-8)
        
        # Mass balance: cumulative sugar added vs biomass proxy (RPM * aeration)
        sugar_var = 'Sugar.feed.rate.Fs.L.h.'
        aer_var = 'Aeration.rate.Fg.L.h.'
        rpm_var = 'Agitator.RPM.RPM.RPM.'
        if all(v in group.columns for v in [sugar_var, aer_var, rpm_var]):
            for w in windows:
                win_data = group[group['window_pct'] == w]
                if len(win_data) > 0:
                    sugar_mean = win_data[sugar_var].mean()
                    aer_mean = win_data[aer_var].mean()
                    rpm_mean = win_data[rpm_var].mean()
                    # Oxygen transfer rate proxy
                    row[f'OTR_proxy_w{w}'] = aer_mean * rpm_mean * (1 + sugar_mean / (sugar_mean + 1e-8))
        
        # Window-to-window ratios (metabolic acceleration)
        for var in ['Aeration.rate.Fg.L.h.', 'Sugar.feed.rate.Fs.L.h.', 
                     'Base.flow.rate.Fb.L.h.', 'Heating.water.flow.rate.Fh.L.h.',
                     'Agitator.RPM.RPM.RPM.', 'Air.head.pressure.pressure.bar.']:
            if var not in group.columns:
                continue
            win_means = group.groupby('window_pct')[var].mean()
            sorted_wins = sorted(win_means.index)
            for i in range(len(sorted_wins)-1):
                w1, w2 = sorted_wins[i], sorted_wins[i+1]
                if w1 in win_means and w2 in win_means and win_means[w1] > 0:
                    row[f'{var}_ratio_{w1}to{w2}'] = win_means[w2] / (win_means[w1] + 1e-8)
        
        # Raman spectral features: dominant PC ratios and slopes
        raman_cols = [c for c in group.columns if c.startswith('spc_')]
        if len(raman_cols) > 5:
            raman_means = group.groupby('window_pct')[raman_cols].mean()
            if len(raman_means) > 0:
                # Ratio of first to second PC-like variable (using actual column indices)
                sorted_ramans = sorted(raman_cols)
                pc1, pc2 = sorted_ramans[:2] if len(sorted_ramans) >= 2 else (sorted_ramans[0], sorted_ramans[0])
                for w in windows:
                    if w in raman_means.index:
                        if raman_means.loc[w, pc2] != 0:
                            row[f'Raman_PC12_ratio_w{w}'] = raman_means.loc[w, pc1] / (raman_means.loc[w, pc2] + 1e-8)
                        # Spectral slope: difference between first and last Raman component
                        first_raman = sorted_ramans[0]
                        last_raman = sorted_ramans[-1]
                        row[f'Raman_slope_w{w}'] = raman_means.loc[w, last_raman] - raman_means.loc[w, first_raman]
        
        # Control type interaction features
        if 'control_type' in group.columns:
            ctrl = group['control_type'].iloc[0]
            for var in ['Aeration.rate.Fg.L.h.', 'Sugar.feed.rate.Fs.L.h.', 'Heating.water.flow.rate.Fh.L.h.']:
                if var in group.columns:
                    win_means = group.groupby('window_pct')[var].mean()
                    for w in windows:
                        if w in win_means.index:
                            row[f'{var}_ctrl_{ctrl}_w{w}'] = win_means[w]
        
        # Trend features (linear fit across windows)
        for var in proc_vars:
            if var not in group.columns:
                continue
            win_means = group.groupby('window_pct')[var].mean()
            if len(win_means) >= 2:
                x = np.array(win_means.index)
                y = win_means.values
                if np.std(x) > 0:
                    coeffs = np.polyfit(x, y, 1)
                    row[f'{var}_trend_slope'] = coeffs[0]
                    # Curvature (quadratic term)
                    if len(win_means) >= 3:
                        coeffs2 = np.polyfit(x, y, 2)
                        row[f'{var}_curvature'] = coeffs2[0]
        
        # Fill missing with 0
        for key in list(row.keys()):
            if pd.isna(row[key]) or np.isinf(row[key]):
                row[key] = 0.0
        
        features_list.append(row)
    
    features = pd.DataFrame(features_list)
    
    # Ensure at most 80 features (excluding sample_id, batch_id)
    max_features = 78
    feature_cols = [c for c in features.columns if c not in ['sample_id', 'batch_id']]
    if len(feature_cols) > max_features:
        # Keep only the most recent features (physics-based ones have priority)
        keep_cols = ['sample_id', 'batch_id'] + feature_cols[:max_features]
        features = features[keep_cols]
    
    return features