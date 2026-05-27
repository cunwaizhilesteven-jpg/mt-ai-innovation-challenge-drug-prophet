Dataset Description
Source Data and Release Scope
This competition dataset is derived from the IndPenSim industrial fed-batch fermentation simulator described by Goldrick et al. The simulator is cited as the scientific source of the benchmark, but the raw simulator package is not distributed in this competition.

Participants must use only organizer-released files. The release is a processed benchmark built from simulation outputs. It retains non-spectral process variables, batch-level control metadata, and PCA-compressed Raman representations, while excluding full raw spectral expansion.

At a glance, each released sample is a processed early-window batch segment generated from simulator output, not the raw simulator package itself.

Reference: Goldrick, S., Ştefan, A., Lovett, D., Montague, G., & Lennox, B. (2015). The development of an industrial-scale fed-batch fermentation simulation. Journal of Biotechnology, 193, 70-82. https://doi.org/10.1016/j.jbiotec.2014.10.029

3.2 Released Files
Participants can see the following files during the competition:

train_series.csv: visible training time-series features.
train_labels.csv: target values for training samples.
test_series.csv: visible test time-series features with hidden targets.
sample_submission.csv: submission template.
Visible data split:

Training: 45 visible batches.
Test: 45 visible batches, including 20 public-leaderboard batches and 25 private-leaderboard batches.
Leaderboard difficulty design:

Public split is biased toward longer and easier windows.
Private split is biased toward shorter windows with heavier missingness and stronger perturbation.
3.3 Feature Layout
The released features are organized as a structured field system. Target values are not included in the input series files and are stored separately in label files.

In published series files, each row contains 108 columns in total:

7 sample-level metadata fields
37 process input fields
64 PCA spectrum fields (spc_001 to spc_064)
control_type and control_type_id are sample-level metadata fields that describe the primary control strategy of each batch. They are observed context features, not future labels to forecast.

In this simulated benchmark, control strategy is defined at the batch level and remains fixed within a batch trajectory (i.e., no intra-batch control-strategy switching).

Control strategy semantics:

recipe: recipe-driven operation with relatively standardized and repeatable feed/control actions.
operator: operator-controlled regime with stronger manual intervention and batch-by-batch decision differences.
apc: advanced process control regime using measurement-feedback control logic to keep operation near target conditions.
Field definitions

Field	Unit	Meaning
Time..h.	h	Elapsed fermentation time from batch start.
Aeration.rate.Fg.L.h.	L/h	Air feed rate into the vessel for oxygen supply control.
Agitator.RPM.RPM.RPM.	RPM	Impeller rotation speed.
Sugar.feed.rate.Fs.L.h.	L/h	Sugar feed rate into the fermenter.
Acid.flow.rate.Fa.L.h.	L/h	Acid addition flow for pH control.
Base.flow.rate.Fb.L.h.	L/h	Base addition flow for pH control.
Heating.cooling.water.flow.rate.Fc.L.h.	L/h	Heating/cooling water flow for thermal control.
Heating.water.flow.rate.Fh.L.h.	L/h	Heating water flow used to raise process temperature.
Water.for.injection.dilution.Fw.L.h.	L/h	Water flow used for dilution/injection.
Air.head.pressure.pressure.bar.	bar	Fermenter head-space pressure.
Dumped.broth.flow.Fremoved.L.h.	L/h	Broth removal/dump flow.
Substrate.concentration.S.g.L.	g/L	Limiting substrate concentration.
Dissolved.oxygen.concentration.DO2.mg.L.	mg/L	Dissolved oxygen concentration in broth.
Penicillin.concentration.P.g.L.	g/L	In-process penicillin concentration (source-data target; not released as input).
Vessel.Volume.V.L.	L	Current liquid volume in reactor.
Vessel.Weight.Wt.Kg.	kg	Reactor weight indicating fill level and mass balance.
pH.pH.pH.	pH	Broth acidity/alkalinity.
Temperature.T.K.	K	Process temperature in Kelvin.
Generated.heat.Q.kJ.	kJ	Process-generated heat.
carbon.dioxide.percent.in.off.gas.CO2outgas...	%	CO2 fraction in off-gas.
PAA.flow.Fpaa.PAA.flow..L.h..	L/h	Phenylacetic acid feed flow.
PAA.concentration.offline.PAA_offline.PAA..g.L...1...	g/L	Offline PAA concentration (often sparse in early windows).
Oil.flow.Foil.L.hr.	L/h	Oil feed flow.
NH_3.concentration.off.line.NH3_offline.NH3..g.L...1...	g/L	Offline NH3 concentration (often sparse).
Oxygen.Uptake.Rate.OUR..g.min...1...	g/min	Oxygen uptake rate of culture.
Oxygen.in.percent.in.off.gas.O2.O2......	%	O2 fraction in off-gas.
Offline.Penicillin.concentration.P_offline.P.g.L...1...	g/L	Offline penicillin assay removed from inputs to avoid target leakage.
Offline.Biomass.concentratio.X_offline.X.g.L...1...	g/L	Offline biomass concentration.
Carbon.evolution.rate.CER.g.h.	g/h	Carbon evolution rate of culture.
Ammonia.shots.NH3_shots.kgs.	kg	Discrete ammonia shot additions.
Viscosity.Viscosity_offline.centPoise.	cP	Offline broth viscosity.
Fault.reference.Fault_ref.Fault.ref.	binary	Fault-condition reference flag.
X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.	binary	Control-regime reference signal.
X1..No.Raman.spec	binary	Raman unavailable indicator.
X1.Raman.spec.recorded	binary	Raman recorded indicator.
X2.PAT.control.PAT_ref.PAT.ref.	binary	PAT-related control reference flag.
Batch.reference.Batch_ref.Batch.ref.	binary	Batch-level reference flag.
Batch.ID	integer	Raw source batch identifier.
Fault.flag	binary	Batch fault-condition indicator.
Derived metadata definitions:

sample_id: batch index plus observation window (e.g., 1_5, 2_10)
batch_id: internal integer batch identifier
control_type: control strategy category (recipe, operator, apc)
control_type_id: numeric control strategy code (0/1/2)
window_pct: visible window percentage (5/10/20/35)
step_idx: zero-based row index within visible window
t_rel: elapsed time from visible-window start (hours)
Raman spectra are not released as full 2,400 raw channels. The benchmark provides PCA-compressed fields (spc_001 to spc_064), which are dimensionless latent variables.

Industrial data-quality effects are intentionally retained through missing values, value perturbation, block-wise missing segments, and partial column dropout.