#!/usr/bin/env python
"""Autonomous feature evolution via genetic algorithm.

Pre-computes ALL possible features (~750 columns), then uses tournament
selection + crossover + mutation to find the optimal subset that minimizes
5-Fold stratified CV MAE. Runs autonomously for N generations.

Unlike the orchestrator, this does NOT write strategy files per evaluation —
everything happens in memory. Only the final best genome is saved as a .py.
"""
import sys
import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).parent

SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id',
        'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...',
           'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.',
             'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.',
             'X1..No.Raman.spec', 'X1.Raman.spec.recorded',
             'X2.PAT.control.PAT_ref.PAT.ref.',
             'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']
Y_SP = 0.9


def robust(arr):
    a = arr.astype(float)
    a = a[~np.isnan(a) & ~np.isinf(a)]
    return a


# ── Feature Generator ────────────────────────────────────────────────────
class FeatureGenerator:
    def __init__(self, df):
        self.df = df
        self.process_cols = [c for c in df.columns
                             if c not in SKIP + LEAKAGE + REFERENCE
                             and not c.startswith('spc_')]
        self.process_cols = [c for c in self.process_cols
                             if c not in LEAKAGE and c not in REFERENCE]
        self.raman_cols = [c for c in df.columns if c.startswith('spc_')]

    def build_all(self):
        grouped = self.df.groupby(['batch_id', 'window_pct'])
        window_features = []

        for (batch, window), group in grouped:
            feat = {'batch_id': batch, 'window_pct': window}
            t = group['t_rel'].values if 't_rel' in group.columns else np.arange(len(group))

            for col in self.process_cols:
                if col in group.columns:
                    v = robust(group[col].values)
                    feat[f'{col}__mean'] = np.mean(v) if len(v) > 0 else 0.0

            raman_vals = []
            for col in self.raman_cols:
                if col in group.columns:
                    v = robust(group[col].values)
                    mv = np.mean(v) if len(v) > 0 else 0.0
                    feat[f'{col}__mean'] = mv
                    raman_vals.append(mv)

            if len(raman_vals) > 0:
                raman_arr = np.array(raman_vals)
                x = np.arange(len(raman_arr))
                if np.std(x) > 0 and np.std(raman_arr) > 0:
                    feat['raman_slope'] = np.polyfit(x, raman_arr, 1)[0]
                else:
                    feat['raman_slope'] = 0.0
                if len(raman_arr) >= 2 and raman_arr[1] != 0:
                    feat['raman_pc1_pc2_ratio'] = raman_arr[0] / abs(raman_arr[1])
                else:
                    feat['raman_pc1_pc2_ratio'] = 0.0
                if len(raman_arr) >= 3:
                    feat['raman_curvature'] = raman_arr[2] - 2 * raman_arr[1] + raman_arr[0]
                else:
                    feat['raman_curvature'] = 0.0
                feat['raman_energy'] = np.sum(raman_arr ** 2)

                raman_snv = (raman_arr - np.mean(raman_arr)) / (np.std(raman_arr) + 1e-8)
                if np.std(x) > 0:
                    feat['aa_r_snv_slope'] = np.polyfit(x, raman_snv, 1)[0]
                else:
                    feat['aa_r_snv_slope'] = 0.0
                if len(raman_snv) >= 3:
                    feat['aa_r_snv_curve'] = raman_snv[2] - 2 * raman_snv[1] + raman_snv[0]
                else:
                    feat['aa_r_snv_curve'] = 0.0
                feat['aa_r_snv_energy'] = np.sum(raman_snv ** 2)

            has_Fh = 'Heating.water.flow.rate.Fh.L.h.' in group.columns
            has_Fc = 'Heating.cooling.water.flow.rate.Fc.L.h.' in group.columns
            has_DO = 'Dissolved.oxygen.concentration.DO2.mg.L.' in group.columns
            has_T = 'Temperature.T.K.' in group.columns

            if has_Fh and has_Fc:
                fh = robust(group['Heating.water.flow.rate.Fh.L.h.'].values)
                fc = robust(group['Heating.cooling.water.flow.rate.Fc.L.h.'].values)
                ml = min(len(fh), len(fc))
                feat['heat_flow_net'] = np.mean(fh[:ml] - fc[:ml]) if ml > 0 else 0.0
            else:
                feat['heat_flow_net'] = 0.0

            if has_T:
                temp = robust(group['Temperature.T.K.'].values)
                feat['temp_stability'] = np.std(temp) / (abs(np.mean(temp)) + 1e-8) if len(temp) > 1 else 0.0
            else:
                feat['temp_stability'] = 0.0

            has_Fb = 'Base.flow.rate.Fb.L.h.' in group.columns
            has_Fa = 'Acid.flow.rate.Fa.L.h.' in group.columns
            if has_Fb and has_Fa:
                fb = robust(group['Base.flow.rate.Fb.L.h.'].values)
                fa = robust(group['Acid.flow.rate.Fa.L.h.'].values)
                feat['base_acid_ratio'] = np.mean(fb) / (abs(np.mean(fa)) + 1e-8) if len(fb) > 0 and len(fa) > 0 else 0.0
            else:
                feat['base_acid_ratio'] = 0.0

            if has_DO and len(t) > 1:
                do_v = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
                if len(do_v) > 1 and np.std(t[:len(do_v)]) > 0:
                    feat['do_consumption_rate'] = abs(np.polyfit(t[:len(do_v)], do_v, 1)[0])
                else:
                    feat['do_consumption_rate'] = 0.0
            else:
                feat['do_consumption_rate'] = 0.0

            has_RPM = 'Agitator.RPM.RPM.RPM.' in group.columns
            if has_RPM and has_DO:
                rpm = robust(group['Agitator.RPM.RPM.RPM.'].values)
                do_v2 = robust(group['Dissolved.oxygen.concentration.DO2.mg.L.'].values)
                ml = min(len(rpm), len(do_v2))
                feat['rpm_per_do'] = np.mean(rpm[:ml]) / (np.mean(do_v2[:ml]) + 1e-6) if ml > 0 else 0.0
            else:
                feat['rpm_per_do'] = 0.0

            has_OUR = 'Oxygen.Uptake.Rate.OUR..g.min...1...' in group.columns
            has_Fg = 'Aeration.rate.Fg.L.h.' in group.columns
            if has_OUR and has_Fg:
                our_v = robust(group['Oxygen.Uptake.Rate.OUR..g.min...1...'].values)
                fg_v = robust(group['Aeration.rate.Fg.L.h.'].values)
                ml = min(len(our_v), len(fg_v))
                feat['our_per_aeration'] = np.mean(our_v[:ml]) / (np.mean(fg_v[:ml]) + 1e-6) if ml > 0 else 0.0
            else:
                feat['our_per_aeration'] = 0.0

            has_SF = 'Sugar.feed.rate.Fs.L.h.' in group.columns
            has_Oil = 'Oil.flow.Foil.L.hr.' in group.columns
            if has_SF:
                sf = robust(group['Sugar.feed.rate.Fs.L.h.'].values)
                if len(sf) > 0:
                    carbon_in = np.mean(sf) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(sf)
                    if has_Oil:
                        oil = robust(group['Oil.flow.Foil.L.hr.'].values)
                        if len(oil) > 0:
                            carbon_in += np.mean(oil) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(oil)
                    feat['aa_mass_bal'] = carbon_in * Y_SP
                else:
                    feat['aa_mass_bal'] = 0.0
            else:
                feat['aa_mass_bal'] = 0.0

            window_features.append(feat)

        df_w = pd.DataFrame(window_features)
        base_names = [c for c in df_w.columns if c not in ['batch_id', 'window_pct']]

        results = []
        for batch in df_w['batch_id'].unique():
            bd = df_w[df_w['batch_id'] == batch]
            feat = {'batch_id': batch}

            def get_vals(col):
                vals = []
                for w in [5, 10, 20, 35]:
                    wd = bd[bd['window_pct'] == w]
                    if len(wd) > 0:
                        v = wd[col].values[0]
                        vals.append(v if not (np.isnan(v) or np.isinf(v)) else 0.0)
                    else:
                        vals.append(0.0)
                return np.array(vals)

            for col in base_names:
                vals = get_vals(col)
                for i, w in enumerate([5, 10, 20, 35]):
                    feat[f'{col}_w{w}'] = vals[i]
                if np.std(vals) > 1e-8:
                    x = np.array([5, 10, 20, 35])
                    if np.std(x) > 0 and np.std(vals) > 0:
                        feat[f'{col}_trend'] = np.polyfit(x, vals, 1)[0]
                    else:
                        feat[f'{col}_trend'] = 0.0
                    feat[f'{col}_max_change'] = np.max(np.abs(np.diff(vals))) if len(vals) > 1 else 0.0
                    feat[f'{col}_early_late_diff'] = vals[-1] - vals[0]
                else:
                    feat[f'{col}_trend'] = 0.0
                    feat[f'{col}_max_change'] = 0.0
                    feat[f'{col}_early_late_diff'] = 0.0

            results.append(feat)

        features = pd.DataFrame(results)
        fc = [c for c in features.columns if c not in ['batch_id']]
        features[fc] = features[fc].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e6, 1e6)

        ctrl_info = self.df[['batch_id', 'control_type']].drop_duplicates()
        features = features.merge(ctrl_info, on='batch_id', how='left')
        ctrl_dummies = pd.get_dummies(features['control_type'], prefix='ctrl')
        features = pd.concat([features, ctrl_dummies], axis=1)
        features = features.drop(columns=['control_type'])

        fc = [c for c in features.columns if c not in ['batch_id']]
        features[fc] = features[fc].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e6, 1e6)

        # Merge labels to get target per batch
        sample_ids = self.df[['batch_id', 'sample_id']].drop_duplicates()
        features = features.merge(sample_ids, on='batch_id', how='left')

        self.feature_names = [c for c in features.columns if c not in ['batch_id', 'sample_id']]
        self.feature_matrix = features[self.feature_names].values.astype(float)
        self.batch_ids = features['batch_id'].values
        self.sample_ids = features['sample_id'].values
        self.ctrl_cols = [c for c in self.feature_names if c.startswith('ctrl_')]
        self.non_ctrl_cols = [c for c in self.feature_names if not c.startswith('ctrl_')]
        return self


# ── Stratified K-Fold ────────────────────────────────────────────────────
def stratified_group_kfold(batch_ids, targets, n_splits=5, seed=42):
    unique_batches = np.unique(batch_ids)
    batch_targets = {b: np.mean(targets[batch_ids == b]) for b in unique_batches}

    all_targets = np.array(list(batch_targets.values()))
    quantiles = np.linspace(0, 100, n_splits + 1)
    bin_edges = np.percentile(all_targets, quantiles)
    bin_edges[-1] += 1

    batch_bins = {}
    for b, t in batch_targets.items():
        for i in range(n_splits):
            if bin_edges[i] <= t < bin_edges[i + 1]:
                batch_bins[b] = i
                break
        else:
            batch_bins[b] = n_splits - 1

    rng = np.random.RandomState(seed)
    fold_batches = [[] for _ in range(n_splits)]
    bin_queues = defaultdict(list)
    for b, bin_idx in batch_bins.items():
        bin_queues[bin_idx].append(b)

    for bin_idx in range(n_splits):
        batches_in_bin = bin_queues[bin_idx]
        rng.shuffle(batches_in_bin)
        for i, b in enumerate(batches_in_bin):
            fold_batches[i % n_splits].append(b)

    fold_indices = []
    for fold in range(n_splits):
        val_mask = np.isin(batch_ids, fold_batches[fold])
        val_idx = np.where(val_mask)[0]
        tr_idx = np.where(~val_mask)[0]
        fold_indices.append((tr_idx, val_idx))
    return fold_indices


# ── Genome ───────────────────────────────────────────────────────────────
class Genome:
    def __init__(self, features, ctrl_cols):
        self.features = list(features)
        self.ctrl_cols = list(ctrl_cols)
        self.fitness = None
        self.importance = None

    @property
    def all_features(self):
        return self.features + self.ctrl_cols

    @property
    def n_features(self):
        return len(self.features) + len(self.ctrl_cols)

    def copy(self):
        g = Genome(list(self.features), list(self.ctrl_cols))
        g.fitness = self.fitness
        g.importance = self.importance
        return g


# ── Evolution Engine ─────────────────────────────────────────────────────
class Evolution:
    def __init__(self, feature_gen, labels, population_size=24, n_folds=5, seed=42):
        self.fg = feature_gen
        # Map sample-level labels to batch-level rows
        label_map = labels.set_index('sample_id')['target_stable_mean']
        self.y = np.array([label_map.get(sid, 0.0)
                          for sid in feature_gen.sample_ids])
        self.batch_ids = feature_gen.batch_ids
        self.n_folds = n_folds
        self.seed = seed
        self.population_size = population_size
        self.generation = 0
        self.population = []
        self.history = []
        self.best_genome = None
        self.eval_count = 0

        # Pre-compute fold indices for multiple seeds to get robust fitness
        self.fold_seeds = [42, 123, 0]
        self.all_fold_indices = [
            stratified_group_kfold(self.batch_ids, self.y, n_folds, fs)
            for fs in self.fold_seeds
        ]
        self.non_ctrl_pool = list(feature_gen.non_ctrl_cols)
        self.ctrl_cols = list(feature_gen.ctrl_cols)

    def get_params(self, n_features):
        # Keep standard LGB params for the sweet spot (40-120 features)
        # where we know 4.18 is achievable. Only tighten for extreme sizes.
        if n_features <= 120:
            return dict(objective='regression_l1', metric='mae', learning_rate=0.02,
                        num_leaves=15, min_data_in_leaf=3, feature_fraction=0.7,
                        bagging_fraction=0.8, bagging_freq=1, lambda_l1=0.1, lambda_l2=0.1,
                        n_estimators=500, verbose=-1, random_state=42)
        elif n_features <= 200:
            return dict(objective='regression_l1', metric='mae', learning_rate=0.02,
                        num_leaves=15, min_data_in_leaf=3, feature_fraction=0.5,
                        bagging_fraction=0.8, bagging_freq=1, lambda_l1=0.3, lambda_l2=0.3,
                        n_estimators=500, verbose=-1, random_state=42)
        else:
            return dict(objective='regression_l1', metric='mae', learning_rate=0.02,
                        num_leaves=12, min_data_in_leaf=3, feature_fraction=0.4,
                        bagging_fraction=0.8, bagging_freq=1, lambda_l1=0.5, lambda_l2=0.5,
                        n_estimators=400, verbose=-1, random_state=42)

    def evaluate(self, genome):
        features = genome.all_features
        col_indices = [self.fg.feature_names.index(f) for f in features
                       if f in self.fg.feature_names]
        X = self.fg.feature_matrix[:, col_indices]
        params = self.get_params(genome.n_features)

        # Evaluate on multiple fold seeds for robust fitness
        all_fold_maes = []
        importances = np.zeros(len(features))

        for fold_indices in self.all_fold_indices:
            for tr, va in fold_indices:
                model = lgb.LGBMRegressor(**params)
                model.fit(X[tr], self.y[tr])
                pred = model.predict(X[va])
                all_fold_maes.append(np.mean(np.abs(pred - self.y[va])))
                for j, imp in enumerate(model.feature_importances_):
                    if j < len(importances):
                        importances[j] += imp / (self.n_folds * len(self.all_fold_indices))

        genome.fitness = np.mean(all_fold_maes)
        genome.importance = dict(zip(features, importances))
        self.eval_count += 1
        return genome.fitness

    def initialize_population(self):
        rng = np.random.RandomState(self.seed)
        pool = list(self.non_ctrl_pool)

        # Seed known-good feature sizes
        for size in [60, 80, 100, 120]:
            if size <= len(pool):
                self.population.append(Genome(
                    rng.choice(pool, size=size, replace=False).tolist(), self.ctrl_cols))

        # Seed known-good feature sets from previous strategies
        seed_configs = [
            ("runs/feature_ranking_10fold.json", "top_80", [80], "v10"),
            ("runs/full_feature_ranking.json", "top_80", [80], "v9"),
            ("runs/expanded_feature_ranking.json", "top_77", [77, 100, 120], "expanded"),
        ]
        for ranking_path_rel, key, sizes, label in seed_configs:
            try:
                rp = ROOT / ranking_path_rel
                if rp.exists():
                    data = json.load(open(rp))
                    feats = data.get(key, [])
                    non_ctrl = [f for f in feats if f in pool]
                    for size in sizes:
                        if len(non_ctrl) >= size:
                            self.population.append(Genome(non_ctrl[:size], self.ctrl_cols))
                            print(f"  Seeded {label} top-{size}: {size} features")
                            break
            except Exception as e:
                print(f"  {label} seed failed: {e}")

        # Fill remaining with random genomes
        while len(self.population) < self.population_size:
            target = rng.randint(40, min(200, len(pool)))
            self.population.append(Genome(
                rng.choice(pool, size=target, replace=False).tolist(), self.ctrl_cols))

        self.population = self.population[:self.population_size]
        print(f"  Initial population: {len(self.population)} genomes")

    def select_parents(self, tournament_size=3):
        rng = np.random.RandomState(self.seed + self.generation * 1000 + self.eval_count)
        evaluated = [g for g in self.population if g.fitness is not None]
        if len(evaluated) < 2:
            idx = rng.choice(len(self.population), size=2, replace=False)
            return self.population[idx[0]], self.population[idx[1]]
        c1 = rng.choice(evaluated, size=tournament_size, replace=False)
        p1 = min(c1, key=lambda g: g.fitness)
        c2 = rng.choice(evaluated, size=tournament_size, replace=False)
        p2 = min(c2, key=lambda g: g.fitness)
        return p1, p2

    def crossover(self, p1, p2):
        rng = np.random.RandomState(self.seed + self.generation * 1000 + self.eval_count + 1)
        set1 = set(p1.features)
        set2 = set(p2.features)
        intersection = set1 & set2
        union = set1 | set2

        target = int((p1.n_features + p2.n_features) / 2 * rng.uniform(0.8, 1.2))
        target = max(35, min(200, target))

        child_features = list(intersection)
        remaining = list(union - intersection)
        rng.shuffle(remaining)
        needed = target - len(child_features) - len(self.ctrl_cols)
        if needed > 0 and len(remaining) > 0:
            child_features.extend(remaining[:needed])

        if len(child_features) + len(self.ctrl_cols) < target:
            new_pool = list(set(self.non_ctrl_pool) - set(child_features))
            rng.shuffle(new_pool)
            extra = target - len(child_features) - len(self.ctrl_cols)
            child_features.extend(new_pool[:extra])

        return Genome(child_features, self.ctrl_cols)

    def mutate(self, genome, rate=0.1):
        rng = np.random.RandomState(self.seed + self.generation * 1000 + self.eval_count + 2)
        feats = list(genome.features)
        n_mut = max(1, int(len(feats) * rate))
        for _ in range(n_mut):
            if rng.random() < 0.4 and len(feats) > 25:
                idx = rng.randint(0, len(feats))
                feats.pop(idx)
            else:
                new_pool = list(set(self.non_ctrl_pool) - set(feats))
                if new_pool:
                    feats.append(new_pool[rng.randint(0, len(new_pool))])
        return Genome(feats, genome.ctrl_cols)

    def evolve_generation(self):
        t0 = time.time()
        self.generation += 1

        for g in self.population:
            if g.fitness is None:
                self.evaluate(g)

        self.population.sort(key=lambda g: g.fitness if g.fitness is not None else 999)
        best = self.population[0]

        if self.best_genome is None or best.fitness < self.best_genome.fitness:
            self.best_genome = best.copy()

        fitnesses = [g.fitness for g in self.population if g.fitness is not None]
        avg_fit = np.mean(fitnesses) if fitnesses else 999
        min_fit = np.min(fitnesses) if fitnesses else 999
        sizes = [g.n_features for g in self.population]

        elapsed = time.time() - t0
        print(f"\nGen {self.generation:3d} | {self.eval_count:4d} evals | {elapsed:.1f}s")
        print(f"  Best:  MAE={min_fit:.4f}  n_feat={best.n_features}")
        print(f"  Avg:   MAE={avg_fit:.4f}  sizes=[{min(sizes)}-{max(sizes)}]")

        if self.best_genome.importance:
            top5 = sorted(self.best_genome.importance.items(),
                          key=lambda x: x[1], reverse=True)[:5]
            print(f"  Top5:  {', '.join(f'{n.split(chr(95))[0]}' for n, _ in top5)}")

        self.history.append(dict(
            generation=self.generation, best_mae=float(min_fit),
            avg_mae=float(avg_fit), best_n_features=best.n_features,
            eval_count=self.eval_count))

        # Elitism + reproduction
        elite_count = max(2, self.population_size // 6)
        new_pop = [g.copy() for g in self.population[:elite_count]]
        while len(new_pop) < self.population_size:
            p1, p2 = self.select_parents()
            child = self.crossover(p1, p2)
            child = self.mutate(child, rate=max(0.05, 0.2 - self.generation * 0.004))
            new_pop.append(child)
        self.population = new_pop
        return best

    def run(self, generations=50):
        print(f"\n{'='*55}")
        print(f"  Genetic Feature Evolution")
        print(f"  Pool: {len(self.non_ctrl_pool)} non-ctrl + {len(self.ctrl_cols)} ctrl")
        print(f"  Pop: {self.population_size} | Gens: {generations} | Folds: {self.n_folds}")
        print(f"{'='*55}")

        print("\n[Init] Seeding population...")
        self.initialize_population()

        print("\n[Evolve] Starting...")
        stall_count = 0
        best_ever = 999

        for gen in range(generations):
            self.evolve_generation()

            current_best = self.population[0].fitness
            if current_best < best_ever - 0.002:
                best_ever = current_best
                stall_count = 0
                print(f"  *** NEW BEST: {best_ever:.4f} ***")
            else:
                stall_count += 1

            if stall_count >= 10:
                print(f"\n  Converged (no improvement in 10 generations)")
                break

        print(f"\n{'='*55}")
        print(f"  Complete: {self.eval_count} evals, {self.generation} gens")
        print(f"  Best MAE: {self.best_genome.fitness:.4f}")
        print(f"  Best n_features: {self.best_genome.n_features}")
        print(f"{'='*55}")

        self.save_results()
        return self.best_genome

    def save_results(self):
        out_dir = ROOT / "runs" / "evolution"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Seed-specific filenames to avoid overwrites
        tag = f"seed{self.seed}"

        best_data = dict(
            seed=self.seed,
            mae=float(self.best_genome.fitness),
            n_features=self.best_genome.n_features,
            features=self.best_genome.all_features,
            top_importance=dict(sorted(
                self.best_genome.importance.items(),
                key=lambda x: x[1], reverse=True)[:30])
        )
        json.dump(best_data, open(out_dir / f"best_genome_{tag}.json", 'w'), indent=2)
        json.dump(self.history, open(out_dir / f"evolution_history_{tag}.json", 'w'), indent=2)

        # Also save as default for compatibility
        json.dump(best_data, open(out_dir / "best_genome.json", 'w'), indent=2)

        # Generate strategy file
        self._write_strategy(out_dir)

        print(f"  Saved to {out_dir}/{tag}")

    def _write_strategy(self, out_dir):
        feats = self.best_genome.all_features
        code = f'''# Name: v23_evolved
# Hypothesis: Genetic algorithm evolved feature set.
# {self.best_genome.n_features} features, CV MAE = {self.best_genome.fitness:.4f}
# {self.generation} gens, {self.eval_count} evals
import pandas as pd
import numpy as np

SKIP = ["sample_id", "batch_id", "control_type", "control_type_id", "window_pct", "step_idx", "t_rel"]
LEAKAGE = ["Offline.Penicillin.concentration.P_offline.P.g.L...1...", "Penicillin.concentration.P.g.L."]
REFERENCE = ["Fault.reference.Fault_ref.Fault.ref.", "X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.",
             "X1..No.Raman.spec", "X1.Raman.spec.recorded", "X2.PAT.control.PAT_ref.PAT.ref.",
             "Batch.reference.Batch_ref.Batch.ref.", "Batch.ID", "Fault.flag"]
Y_SP = 0.9

EVOLVED = {json.dumps(feats)}

def robust(arr):
    a = arr.astype(float)
    a = a[~np.isnan(a) & ~np.isinf(a)]
    return a

def extract_features(df):
    process_cols = [c for c in df.columns if c not in SKIP + LEAKAGE + REFERENCE and not c.startswith("spc_")]
    process_cols = [c for c in process_cols if c not in LEAKAGE and c not in REFERENCE]
    raman_cols = [c for c in df.columns if c.startswith("spc_")]
    grouped = df.groupby(["batch_id", "window_pct"])
    window_features = []
    for (batch, window), group in grouped:
        feat = {{"batch_id": batch, "window_pct": window}}
        t = group["t_rel"].values if "t_rel" in group.columns else np.arange(len(group))
        for col in process_cols:
            if col in group.columns:
                v = robust(group[col].values)
                feat[f"{{col}}__mean"] = np.mean(v) if len(v) > 0 else 0.0
        raman_vals = []
        for col in raman_cols:
            if col in group.columns:
                v = robust(group[col].values)
                raman_vals.append(np.mean(v) if len(v) > 0 else 0.0)
        if len(raman_vals) > 0:
            raman_arr = np.array(raman_vals)
            x = np.arange(len(raman_arr))
            if np.std(x) > 0 and np.std(raman_arr) > 0:
                feat["raman_slope"] = np.polyfit(x, raman_arr, 1)[0]
            else:
                feat["raman_slope"] = 0.0
            if len(raman_arr) >= 2 and raman_arr[1] != 0:
                feat["raman_pc1_pc2_ratio"] = raman_arr[0] / abs(raman_arr[1])
            else:
                feat["raman_pc1_pc2_ratio"] = 0.0
            if len(raman_arr) >= 3:
                feat["raman_curvature"] = raman_arr[2] - 2*raman_arr[1] + raman_arr[0]
            else:
                feat["raman_curvature"] = 0.0
            feat["raman_energy"] = np.sum(raman_arr**2)
            raman_snv = (raman_arr - np.mean(raman_arr)) / (np.std(raman_arr) + 1e-8)
            if np.std(x) > 0:
                feat["aa_r_snv_slope"] = np.polyfit(x, raman_snv, 1)[0]
            else:
                feat["aa_r_snv_slope"] = 0.0
            if len(raman_snv) >= 3:
                feat["aa_r_snv_curve"] = raman_snv[2] - 2*raman_snv[1] + raman_snv[0]
            else:
                feat["aa_r_snv_curve"] = 0.0
            feat["aa_r_snv_energy"] = np.sum(raman_snv**2)
        has_Fh = "Heating.water.flow.rate.Fh.L.h." in group.columns
        has_Fc = "Heating.cooling.water.flow.rate.Fc.L.h." in group.columns
        has_DO = "Dissolved.oxygen.concentration.DO2.mg.L." in group.columns
        has_T = "Temperature.T.K." in group.columns
        if has_Fh and has_Fc:
            fh = robust(group["Heating.water.flow.rate.Fh.L.h."].values)
            fc = robust(group["Heating.cooling.water.flow.rate.Fc.L.h."].values)
            ml = min(len(fh), len(fc))
            feat["heat_flow_net"] = np.mean(fh[:ml] - fc[:ml]) if ml > 0 else 0.0
        else:
            feat["heat_flow_net"] = 0.0
        if has_T:
            temp = robust(group["Temperature.T.K."].values)
            feat["temp_stability"] = np.std(temp) / (abs(np.mean(temp)) + 1e-8) if len(temp) > 1 else 0.0
        else:
            feat["temp_stability"] = 0.0
        has_Fb = "Base.flow.rate.Fb.L.h." in group.columns
        has_Fa = "Acid.flow.rate.Fa.L.h." in group.columns
        if has_Fb and has_Fa:
            fb = robust(group["Base.flow.rate.Fb.L.h."].values)
            fa = robust(group["Acid.flow.rate.Fa.L.h."].values)
            feat["base_acid_ratio"] = np.mean(fb) / (abs(np.mean(fa)) + 1e-8) if len(fb) > 0 and len(fa) > 0 else 0.0
        else:
            feat["base_acid_ratio"] = 0.0
        if has_DO and len(t) > 1:
            do_v = robust(group["Dissolved.oxygen.concentration.DO2.mg.L."].values)
            if len(do_v) > 1 and np.std(t[:len(do_v)]) > 0:
                feat["do_consumption_rate"] = abs(np.polyfit(t[:len(do_v)], do_v, 1)[0])
            else:
                feat["do_consumption_rate"] = 0.0
        else:
            feat["do_consumption_rate"] = 0.0
        has_RPM = "Agitator.RPM.RPM.RPM." in group.columns
        if has_RPM and has_DO:
            rpm = robust(group["Agitator.RPM.RPM.RPM."].values)
            do_v2 = robust(group["Dissolved.oxygen.concentration.DO2.mg.L."].values)
            ml = min(len(rpm), len(do_v2))
            feat["rpm_per_do"] = np.mean(rpm[:ml]) / (np.mean(do_v2[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat["rpm_per_do"] = 0.0
        has_OUR = "Oxygen.Uptake.Rate.OUR..g.min...1..." in group.columns
        has_Fg = "Aeration.rate.Fg.L.h." in group.columns
        if has_OUR and has_Fg:
            our_v = robust(group["Oxygen.Uptake.Rate.OUR..g.min...1..."].values)
            fg_v = robust(group["Aeration.rate.Fg.L.h."].values)
            ml = min(len(our_v), len(fg_v))
            feat["our_per_aeration"] = np.mean(our_v[:ml]) / (np.mean(fg_v[:ml]) + 1e-6) if ml > 0 else 0.0
        else:
            feat["our_per_aeration"] = 0.0
        has_SF = "Sugar.feed.rate.Fs.L.h." in group.columns
        has_Oil = "Oil.flow.Foil.L.hr." in group.columns
        if has_SF:
            sf = robust(group["Sugar.feed.rate.Fs.L.h."].values)
            if len(sf) > 0:
                carbon_in = np.mean(sf) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(sf)
                if has_Oil:
                    oil = robust(group["Oil.flow.Foil.L.hr."].values)
                    if len(oil) > 0:
                        carbon_in += np.mean(oil) * max(t[-1] - t[0], 0.1) if len(t) > 1 else np.mean(oil)
                feat["aa_mass_bal"] = carbon_in * Y_SP
            else:
                feat["aa_mass_bal"] = 0.0
        else:
            feat["aa_mass_bal"] = 0.0
        window_features.append(feat)

    df_w = pd.DataFrame(window_features)
    base_names = [c for c in df_w.columns if c not in ["batch_id", "window_pct"]]
    results = []
    for batch in df_w["batch_id"].unique():
        bd = df_w[df_w["batch_id"] == batch]
        feat = {{"batch_id": batch}}
        def get_vals(col):
            vals = []
            for w in [5, 10, 20, 35]:
                wd = bd[bd["window_pct"] == w]
                if len(wd) > 0:
                    v = wd[col].values[0]
                    vals.append(v if not (np.isnan(v) or np.isinf(v)) else 0.0)
                else:
                    vals.append(0.0)
            return np.array(vals)
        for col in base_names:
            vals = get_vals(col)
            for i, w in enumerate([5, 10, 20, 35]):
                feat[f"{{col}}_w{{w}}"] = vals[i]
            if np.std(vals) > 1e-8:
                x = np.array([5, 10, 20, 35])
                if np.std(x) > 0 and np.std(vals) > 0:
                    feat[f"{{col}}_trend"] = np.polyfit(x, vals, 1)[0]
                else:
                    feat[f"{{col}}_trend"] = 0.0
                feat[f"{{col}}_max_change"] = np.max(np.abs(np.diff(vals))) if len(vals) > 1 else 0.0
                feat[f"{{col}}_early_late_diff"] = vals[-1] - vals[0]
            else:
                feat[f"{{col}}_trend"] = 0.0
                feat[f"{{col}}_max_change"] = 0.0
                feat[f"{{col}}_early_late_diff"] = 0.0
        results.append(feat)
    features = pd.DataFrame(results)
    fc = [c for c in features.columns if c not in ["batch_id"]]
    features[fc] = features[fc].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e6, 1e6)
    ctrl_info = df[["batch_id", "control_type"]].drop_duplicates()
    features = features.merge(ctrl_info, on="batch_id", how="left")
    ctrl_dummies = pd.get_dummies(features["control_type"], prefix="ctrl")
    features = pd.concat([features, ctrl_dummies], axis=1)
    features = features.drop(columns=["control_type"])
    sample_ids = df[["batch_id", "sample_id"]].drop_duplicates()
    features = features.merge(sample_ids, on="batch_id", how="left")
    keep = ["sample_id", "batch_id"] + [c for c in EVOLVED if c in features.columns]
    features = features[keep]
    return features
'''
        with open(ROOT / "strategies" / "claude_v23_evolved.py", 'w', encoding='utf-8') as f:
            f.write(code)


# ── Main ─────────────────────────────────────────────────────────────────
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Genetic Feature Evolution")
    parser.add_argument('--generations', type=int, default=50)
    parser.add_argument('--population', type=int, default=24)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    print("=" * 55)
    print("  Autonomous Feature Evolution Engine")
    print("=" * 55)

    print("\n[Load] Loading data...")
    df = pd.read_csv(ROOT / "kaggle_upload" / "train_series.csv")
    labels = pd.read_csv(ROOT / "kaggle_upload" / "train_labels.csv")

    print("[Feat] Generating full feature matrix...")
    fg = FeatureGenerator(df).build_all()
    print(f"  {len(fg.feature_names)} total ({len(fg.non_ctrl_cols)} non-ctrl, {len(fg.ctrl_cols)} ctrl)")

    evo = Evolution(fg, labels, population_size=args.population,
                    n_folds=args.folds, seed=args.seed)
    best = evo.run(generations=args.generations)

    print(f"\nFinal best: MAE={best.fitness:.4f} with {best.n_features} features")
    return 0


if __name__ == "__main__":
    sys.exit(main())
