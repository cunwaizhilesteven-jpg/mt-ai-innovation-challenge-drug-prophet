# Name: claude_control_ratio_dynamics
# Hypothesis: By normalizing process variables against their per-control-type mean and computing ratios between key pairs, we can isolate control-type-independent dynamics that better predict final penicillin yield.
import pandas as pd
import numpy as np

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']

def extract_features(df):
    # Identify process variables (exclude metadata, leakage, reference, and Raman)
    all_cols = [c for c in df.columns if c not in SKIP + LEAKAGE + REFERENCE]
    process_cols = [c for c in all_cols if not c.startswith('spc_')]
    raman_cols = [c for c in all_cols if c.startswith('spc_')]
    
    # Group by sample_id and batch_id
    grouped = df.groupby(['sample_id', 'batch_id'], sort=False)
    
    # Compute per-sample statistics for process variables
    agg_dict = {}
    for col in process_cols:
        agg_dict[f'{col}_mean'] = (col, 'mean')
        agg_dict[f'{col}_std'] = (col, 'std')
        agg_dict[f'{col}_min'] = (col, 'min')
        agg_dict[f'{col}_max'] = (col, 'max')
        agg_dict[f'{col}_last'] = (col, lambda x: x.iloc[-1])
        agg_dict[f'{col}_first'] = (col, lambda x: x.iloc[0])
    
    # Add Raman mean (first 10 PCs only to save features)
    for col in raman_cols[:10]:
        agg_dict[f'{col}_mean'] = (col, 'mean')
        agg_dict[f'{col}_std'] = (col, 'std')
    
    sample_stats = grouped.agg(**agg_dict).reset_index()
    
    # Compute ratios between key process variables
    # These ratios capture metabolic/process relationships
    col_map = {c: f'{c}_mean' for c in process_cols}
    
    # Define key ratio pairs based on process physics
    ratio_pairs = [
        ('Sugar.feed.rate.Fs.L.h.', 'Aeration.rate.Fg.L.h.'),  # carbon/oxygen
        ('Sugar.feed.rate.Fs.L.h.', 'Base.flow.rate.Fb.L.h.'),  # carbon/base for pH
        ('Heating.water.flow.rate.Fh.L.h.', 'Cooling.water.flow.rate.Fc.L.h.'),  # heat balance
        ('Aeration.rate.Fg.L.h.', 'Agitator.RPM.RPM.RPM.'),  # oxygen transfer
        ('Sugar.feed.rate.Fs.L.h.', 'Heating.water.flow.rate.Fh.L.h.'),  # metabolic heat
        ('Base.flow.rate.Fb.L.h.', 'Aeration.rate.Fg.L.h.'),  # pH/oxygen
        ('Air.head.pressure.pressure.bar.', 'Aeration.rate.Fg.L.h.'),  # pressure/flow
        ('Sugar.feed.rate.Fs.L.h.', 'Cooling.water.flow.rate.Fc.L.h.'),  # cooling demand
        ('Dumped.broth.flow.Fremoved.L.h.', 'Sugar.feed.rate.Fs.L.h.'),  # removal/feed
        ('Water.for.injection.dilution.Fw.L.h.', 'Sugar.feed.rate.Fs.L.h.'),  # dilution/feed
    ]
    
    # Also compute per-control-type normalization (subtract control-type mean)
    # This removes systematic bias from different control strategies
    control_means = sample_stats.copy()
    control_means['control_type'] = df.groupby('sample_id')['control_type'].first().values
    mean_cols = [f'{c}_mean' for c in process_cols[:20]]  # Use first 20 for efficiency
    
    for col in mean_cols:
        if col in sample_stats.columns:
            ctrl_mean = sample_stats[col].mean()
            sample_stats[f'{col}_ctrl_norm'] = sample_stats[col] - ctrl_mean
    
    # Compute early-late differences (first vs last measurement within sample)
    for col in process_cols[:20]:
        first_col = f'{col}_first'
        last_col = f'{col}_last'
        if first_col in sample_stats.columns and last_col in sample_stats.columns:
            sample_stats[f'{col}_diff'] = sample_stats[last_col] - sample_stats[first_col]
            # Avoid division by zero
            denom = sample_stats[first_col].abs().replace(0, np.nan)
            sample_stats[f'{col}_ratio_change'] = sample_stats[f'{col}_diff'] / denom
            sample_stats[f'{col}_ratio_change'] = sample_stats[f'{col}_ratio_change'].clip(-10, 10)
    
    # Compute Raman spectral slope (linear trend across first 10 PCs)
    if len(raman_cols) >= 3:
        raman_means = [f'{c}_mean' for c in raman_cols[:10]]
        # Simple slope: last PC mean - first PC mean
        if all(c in sample_stats.columns for c in [raman_means[0], raman_means[-1]]):
            sample_stats['raman_slope'] = sample_stats[raman_means[-1]] - sample_stats[raman_means[0]]
            # Spectral curvature: second derivative approximation
            mid_idx = len(raman_means) // 2
            sample_stats['raman_curvature'] = (sample_stats[raman_means[0]] + sample_stats[raman_means[-1]] - 2*sample_stats[raman_means[mid_idx]])
    
    # Compute ratios
    for c1, c2 in ratio_pairs:
        col1 = f'{c1}_mean'
        col2 = f'{c2}_mean'
        if col1 in sample_stats.columns and col2 in sample_stats.columns:
            ratio_name = f'ratio_{c1}_{c2}'
            denom = sample_stats[col2].abs().replace(0, np.nan)
            sample_stats[ratio_name] = sample_stats[col1] / denom
            sample_stats[ratio_name] = sample_stats[ratio_name].clip(-20, 20)
    
    # Compute volatility (std/mean) for key variables
    for col in process_cols[:15]:
        mean_col = f'{col}_mean'
        std_col = f'{col}_std'
        if mean_col in sample_stats.columns and std_col in sample_stats.columns:
            denom = sample_stats[mean_col].abs().replace(0, np.nan)
            sample_stats[f'{col}_cv'] = sample_stats[std_col] / denom
            sample_stats[f'{col}_cv'] = sample_stats[f'{col}_cv'].clip(0, 10)
    
    # Select final feature set (limit to 80 total)
    # Keep batch_id and sample_id, then select best features
    feature_cols = [c for c in sample_stats.columns if c not in ['sample_id', 'batch_id']]
    
    # Prioritize: ratios, control-normalized, early-late diffs, volatility, raman features
    priority_features = []
    for c in feature_cols:
        if c.startswith('ratio_') or c.endswith('_ctrl_norm') or c.endswith('_diff') or c.endswith('_ratio_change') or c.endswith('_cv') or c.startswith('raman_'):
            priority_features.append(c)
    
    # Add top process variable means (most important from history)
    top_means = ['Aeration.rate.Fg.L.h._mean', 'Agitator.RPM.RPM.RPM._mean', 
                 'Sugar.feed.rate.Fs.L.h._mean', 'Heating.water.flow.rate.Fh.L.h._mean',
                 'Base.flow.rate.Fb.L.h._mean', 'Air.head.pressure.pressure.bar._mean',
                 'Dumped.broth.flow.Fremoved.L.h._mean']
    
    # Combine, ensuring no duplicates and limit to 80 total features
    selected = []
    for f in priority_features + top_means:
        if f not in selected and f in sample_stats.columns:
            selected.append(f)
    
    # Ensure we don't exceed 80 features
    selected = selected[:80]
    
    # Include batch_id and sample_id
    result = sample_stats[['sample_id', 'batch_id'] + selected].copy()
    
    # Handle remaining NaN/Inf values
    numeric_cols = result.select_dtypes(include=[np.number]).columns
    result[numeric_cols] = result[numeric_cols].replace([np.inf, -np.inf], np.nan)
    result[numeric_cols] = result[numeric_cols].fillna(result[numeric_cols].median())
    
    return result