# Optimizer comparison: CrabNet v2, particle packing and Olympus

Reviewer 2 asked whether optimization algorithms behave differently, or more
informatively, on this dataset than on established benchmarks such as Olympus or the
particle-packing benchmark. This folder holds a side-by-side comparison of the eight
strategies of Figure 5 on nine benchmarks, run on BYU ORC (issue 73).

Code: `scripts/crabnet_hyperparameter/optimizer_benchmark.py` (campaigns, tables and
figures), `olympus_bridge.py` (Olympus in its own Python 3.7 container) and
`optimizer_benchmark_orc.sh` (containers, Slurm submission, resubmission, collect).

## Results (collected 01:34 UTC on 1 January 2027: 3,040 of 3,040 campaigns)

**What sets CrabNet apart (feature table below).** Of the nine benchmarks, CrabNet is the only one that is high-dimensional and built from real or simulated data (Styblinski-Tang also has 23 inputs but is analytic; the others have 3 to 8), and the only one with a fidelity parameter whose cost was measured (`train_frac`, A100 runtime). It also has mixed variables, linear constraints, noise measured from repeated runs, and a trade-off between accuracy and runtime (MAE and RMSE act as one objective). `suzuki_i` has two objectives and particle packing has several outputs and possible fidelity settings, with 4 and 8 inputs.

**Ranking result (single objective, full fidelity, which is all these campaigns test).** CrabNet ranks the strategies much as the other benchmarks do and separates them about as sharply as the least sharp of them. Its ranking agrees with the consensus of the other eight benchmarks (Spearman 0.74), and the strategy explains about as much of the variation in the gain on CrabNet (epsilon squared 0.57) as on the least sharp Olympus emulators and test functions (0.56 to 0.71). On almost every benchmark the model-based strategies lead, the space-filling designs and the GA stay near random search, and grid search is erratic (good on fullerenes and suzuki_i, whose best points lie on the bounds of the space, which the grid levels include, and far below random on HPLC, Levy and Styblinski-Tang). CrabNet is one of the hard benchmarks: the model-based strategies reach a mean gain of 0.27, as on HPLC (0.36) and the 23-D Styblinski-Tang function (0.23), against 0.67 to 0.88 on the 2- to 5-D benchmarks.

**SAASBO check.** SAASBO assumes that only a few inputs matter. Paired by seed (own noise), its gain minus that of default Ax is −0.03 (95% interval −0.10 to 0.04) on CrabNet and −0.17 (95% interval −0.22 to −0.12) on Styblinski-Tang, where every input matters equally; minus BoFire 0.03 (95% interval −0.06 to 0.11) and −0.13 (95% interval −0.19 to −0.06); minus random 0.27 (95% interval 0.19 to 0.36) and 0.11 (95% interval 0.04 to 0.18). The surrogate's MAE depends mostly on a few inputs: alpha and emb_scaler explain 57% of its variance and, with criterion and epochs_step, 80% (first-order shares over 200,000 feasible random sets at train_frac = 1; all first-order shares sum to 90%), and 16 of the 23 inputs have total effects below 0.5% each. Table: `results/saasbo_check.csv` and `results/importance.csv`.

**Noise.** CrabNet's measured noise is small next to the spread of MAE over the space (RMS 0.011 eV against an SD of 0.124 eV), but adding it lowers the gain of Ax by 0.09 (0.02 to 0.16) and of Ax with SAASBO by 0.12 (0.05 to 0.20), paired by seed; for the GA and BoFire the 95% intervals include 0. The surrogate overstates the run-to-run noise at full fidelity, so the effect of the real noise is probably smaller. The noise is about as large near the optimum as elsewhere (RMS 0.011 eV among the best tenth of the points sampled by random search and the space-filling designs, 0.010 eV over all of them). The measured repeats agree: the median SD of MAE between repeats at train_frac = 1 is 0.0045 eV for the good paired sets and 0.0046 eV for the random ones (`../paired_fidelity/measured.json`), and in the deposited sets with train_frac >= 0.8 and at least three runs it is 0.0056 eV for the best tenth by mean MAE and 0.0058 eV for all. Constant Gaussian noise of the same average size gives the same ranking of the strategies (Spearman 1.00 between the two rankings) and costs about as much: the best point found by the model-based strategies loses 0.09 of gain on average with constant noise and 0.08 with the measured noise, and for the non-adaptive designs the best observation, the point a user would pick, loses 0.04 against 0.03. Paired by seed, no strategy's difference between the two kinds of noise is significant. The particle-packing surrogate is the opposite case: at 1,000 particles its noise is six times the spread of its noise-free values, and with that noise the model-based strategies lose their whole advantage (mean gain 0.82 without noise, 0.03 with it).

**Multi-fidelity and multi-objective tests (20 campaigns per strategy).** Multi-fidelity, budget 2.5 A100 GPU hours per campaign (50 x the median full-fidelity runtime of random sets, 179 s): noise-free MAE at train_frac = 1 of the recommended set 0.369 eV for random search and 0.364 eV for BoFire at train_frac = 1, 0.360 eV for two-stage screening, 0.367 eV for Hyperband and 0.362 eV for TPE with Hyperband, 0.382 eV for BoFire's multi-fidelity strategy; in the surrogate, a run at train_frac = 1/9 or 1/3 costs a median 14% or 37% of the same set at 1 (sets that Hyperband and TPE with Hyperband ran at all three fidelities; measured on the A100 for the random paired sets, 13% and 34%). 4 of the 20 campaigns of BoFire's multi-fidelity strategy stopped with ModelFittingError and kept the last recommendation. Multi-objective (MAE and log10 runtime, 50 evaluations): share of the best known hypervolume 0.78 for BoFire MOBO, 0.65 for random search, 0.66 for Sobol and 0.66 for NSGA-II (reference point 0.653 eV and 829 s). Tables: `results/crabnet_mf_summary.csv`, `results/crabnet_mo_summary.csv`.

### Gain over random search after 50 evaluations, each benchmark's own noise

Mean gain over the campaigns, with the 95% bootstrap interval of the strategy's rank (1 = best) in parentheses.

| Strategy | CrabNet v2 | Particle packing | Fullerenes | Suzuki i | HPLC | OER plate | Branin | Levy | Styblinski-Tang |
|---|---|---|---|---|---|---|---|---|---|
| Random | −0.00 (4-7) | 0.04 (1-5) | −0.01 (5-8) | −0.12 (5-8) | −0.09 (4-6) | 0.01 (6-7) | −0.32 (4-7) | −0.05 (4-6) | 0.02 (6-7) |
| Grid | −0.40 (8) | −0.12 (6-8) | 0.64 (1-4) | 0.53 (3-4) | −2.99 (8) | −0.19 (8) | −0.37 (4-7) | −5.32 (8) | −2.92 (8) |
| Sobol | 0.00 (4-7) | 0.01 (2-6) | −0.09 (5-8) | −0.16 (5-8) | −0.13 (4-6) | 0.16 (5-6) | −0.34 (4-8) | −0.22 (5-7) | 0.07 (5-7) |
| LHS | 0.00 (4-7) | −0.02 (2-7) | −0.13 (5-8) | −0.11 (5-8) | −0.34 (5-7) | 0.22 (4-6) | −0.76 (4-8) | −0.28 (5-7) | 0.12 (3-6) |
| GA | 0.04 (4-7) | −0.25 (7-8) | −0.00 (5-8) | 0.11 (5-7) | −0.76 (6-7) | 0.40 (4-5) | −1.42 (4-8) | 0.09 (4-5) | 0.15 (3-5) |
| Ax | 0.30 (1-3) | 0.04 (1-6) | 0.66 (1-4) | 0.53 (3-4) | 0.40 (1-3) | 0.78 (1-3) | 0.89 (1-3) | 0.69 (2-3) | 0.30 (1-2) |
| Ax + SAASBO | 0.27 (1-3) | 0.03 (1-6) | 0.67 (1-4) | 0.76 (2) | 0.40 (1-3) | 0.82 (1-2) | 0.86 (1-3) | 0.77 (1-2) | 0.13 (3-6) |
| BoFire | 0.25 (1-3) | 0.03 (1-6) | 0.68 (1-4) | 0.86 (1) | 0.28 (1-3) | 0.69 (2-3) | 0.90 (1-3) | 0.72 (1-3) | 0.26 (1-2) |

### Without noise

| Strategy | CrabNet v2 | Particle packing | Fullerenes | Suzuki i | HPLC | OER plate | Branin | Levy | Styblinski-Tang |
|---|---|---|---|---|---|---|---|---|---|
| Random | −0.00 (4-7) | 0.04 (4-6) | −0.05 (5-7) | −0.06 (5-8) | −0.10 (4-6) | 0.02 (6-7) | −0.32 (4-8) | −0.05 (4-6) | 0.02 (6-7) |
| Grid | −0.40 (8) | −0.12 (6-8) | 0.56 (4) | 0.55 (4) | −3.06 (8) | −0.18 (8) | −0.37 (4-7) | −5.32 (8) | −2.92 (8) |
| Sobol | 0.00 (4-7) | 0.01 (4-6) | −0.25 (6-8) | −0.09 (5-8) | −0.15 (4-6) | 0.18 (5-6) | −0.34 (4-8) | −0.22 (5-7) | 0.07 (5-7) |
| LHS | 0.00 (4-7) | −0.02 (4-7) | −0.27 (6-8) | −0.07 (5-8) | −0.36 (5-7) | 0.23 (4-6) | −0.76 (4-8) | −0.28 (5-7) | 0.12 (3-6) |
| GA | 0.09 (4-6) | −0.08 (5-8) | −0.10 (5-8) | 0.10 (5-8) | −0.69 (5-7) | 0.39 (4-5) | −1.17 (4-8) | 0.04 (4-6) | 0.14 (3-5) |
| Ax | 0.39 (1-2) | 0.79 (1-3) | 0.77 (1-2) | 0.82 (2-3) | 0.41 (2-3) | 0.87 (1-3) | 1.00 (1-2) | 0.72 (2-3) | 0.26 (1-2) |
| Ax + SAASBO | 0.40 (1-2) | 0.83 (1-3) | 0.72 (1-3) | 0.86 (1-3) | 0.71 (1) | 0.90 (1-2) | 1.00 (2-3) | 0.81 (1-3) | 0.17 (3-5) |
| BoFire | 0.28 (2-3) | 0.82 (1-3) | 0.72 (1-3) | 0.92 (1-2) | 0.42 (2-3) | 0.86 (2-3) | 1.00 (2-3) | 0.84 (1-2) | 0.25 (1-2) |

### How sharply each benchmark separates the strategies

epsilon2: share of the rank variance of the gain explained by the strategy (Kruskal-Wallis H / (n - 1)); eta2: the same on the raw gains, which long tails inflate; pairs: strategy pairs that differ (Mann-Whitney U, Holm-adjusted p < 0.05).

| Benchmark | noise | epsilon2 | eta2 | pairs different | best method (gain) | spread |
|---|---|---|---|---|---|---|
| CrabNet v2 | rank | 0.57 | 0.59 | 19/28 | Ax (0.30) | 0.70 |
| CrabNet v2 | none | 0.66 | 0.64 | 18/28 | Ax + SAASBO (0.40) | 0.80 |
| CrabNet v2 | gauss | 0.53 | 0.55 | 15/28 | Ax (0.33) | 0.73 |
| Particle packing | rank | 0.16 | 0.19 | 4/28 | Random (0.04) | 0.29 |
| Particle packing | none | 0.73 | 0.86 | 15/28 | Ax + SAASBO (0.83) | 0.95 |
| Fullerenes | bnn | 0.68 | 0.61 | 16/28 | BoFire (0.68) | 0.80 |
| Fullerenes | none | 0.73 | 0.62 | 17/28 | Ax (0.77) | 1.04 |
| Suzuki i | bnn | 0.57 | 0.44 | 17/28 | BoFire (0.86) | 1.01 |
| Suzuki i | none | 0.69 | 0.52 | 19/28 | BoFire (0.92) | 1.00 |
| HPLC | bnn | 0.59 | 0.77 | 17/28 | Ax + SAASBO (0.40) | 3.39 |
| HPLC | none | 0.64 | 0.77 | 20/28 | Ax + SAASBO (0.71) | 3.77 |
| OER plate | bnn | 0.67 | 0.65 | 20/28 | Ax + SAASBO (0.82) | 1.02 |
| OER plate | none | 0.77 | 0.75 | 19/28 | Ax + SAASBO (0.90) | 1.08 |
| Branin | gauss | 0.56 | 0.21 | 15/28 | BoFire (0.90) | 2.32 |
| Branin | none | 0.71 | 0.17 | 16/28 | Ax (1.00) | 2.17 |
| Levy | gauss | 0.71 | 0.86 | 19/28 | Ax + SAASBO (0.77) | 6.09 |
| Levy | none | 0.74 | 0.86 | 19/28 | BoFire (0.84) | 6.16 |
| Styblinski-Tang | gauss | 0.62 | 0.98 | 20/28 | Ax (0.30) | 3.22 |
| Styblinski-Tang | none | 0.59 | 0.99 | 18/28 | Ax (0.26) | 3.18 |

### Separation among the three model-based strategies (own noise)

Mean gain (campaigns); epsilon2 and pairs (Holm-adjusted Mann-Whitney U, p < 0.05) over Ax, Ax + SAASBO and BoFire only.

| Benchmark | Ax | Ax + SAASBO | BoFire | epsilon2 (3 strategies) | pairs different (of 3) | spread |
|---|---|---|---|---|---|---|
| CrabNet v2 | 0.30 (n=20) | 0.27 (n=20) | 0.25 (n=20) | 0.02 | 0 | 0.05 |
| Particle packing | 0.04 (n=20) | 0.03 (n=20) | 0.03 (n=20) | 0.01 | 0 | 0.01 |
| Fullerenes | 0.66 (n=20) | 0.67 (n=20) | 0.68 (n=20) | 0.00 | 0 | 0.02 |
| Suzuki i | 0.53 (n=20) | 0.76 (n=20) | 0.86 (n=20) | 0.12 | 0 | 0.33 |
| HPLC | 0.40 (n=20) | 0.40 (n=20) | 0.28 (n=20) | 0.01 | 0 | 0.12 |
| OER plate | 0.78 (n=20) | 0.82 (n=20) | 0.69 (n=20) | 0.06 | 0 | 0.14 |
| Branin | 0.89 (n=20) | 0.86 (n=20) | 0.90 (n=20) | 0.02 | 0 | 0.05 |
| Levy | 0.69 (n=20) | 0.77 (n=20) | 0.72 (n=20) | 0.04 | 0 | 0.08 |
| Styblinski-Tang | 0.30 (n=20) | 0.13 (n=20) | 0.26 (n=20) | 0.29 | 2 | 0.17 |

### Agreement between benchmarks

- Kendall's W over the nine benchmarks, own noise: 0.64 (95% bootstrap interval 0.53 to 0.71); without CrabNet 0.63; Spearman correlation of CrabNet's ranking with the mean ranking of the other eight 0.74 (8 strategies).
- Without noise: W = 0.75, without CrabNet 0.75, CrabNet against the others 0.83.
- Pairwise Spearman correlations with intervals: `results/agreement.csv`.

### Effect of noise

Change in mean gain when the benchmark's own noise is added (paired by seed): best point evaluated / point a user would pick (best observed). `*`: 95% bootstrap interval of the first excludes 0. Designs: mean change of the picked score for the four designs (their evaluated points do not depend on the noise). Last column: Spearman correlation of the strategies' mean gains with and without noise.

| Benchmark | comparison | GA | Ax | Ax + SAASBO | BoFire | designs (picked) | ranking rho |
|---|---|---|---|---|---|---|---|
| CrabNet v2 | rank - none | −0.05 / −0.10 | −0.09* / −0.15 | −0.12* / −0.21 | −0.03 / −0.10 | −0.03 | 0.98 |
| CrabNet v2 | rank - gauss | −0.02 / 0.00 | −0.03 / 0.01 | −0.03 / −0.06 | 0.07 / 0.10 | 0.00 | 1.00 |
| Particle packing | rank - none | −0.17* / −0.50 | −0.75* / −1.17 | −0.80* / −1.53 | −0.79* / −1.38 | −0.56 | 0.74 |
| Fullerenes | bnn - none | 0.09 / −0.44 | −0.11* / −0.49 | −0.06 / −0.41 | −0.04 / −0.72 | −0.43 | 0.88 |
| Suzuki i | bnn - none | 0.01 / −0.26 | −0.30* / −0.46 | −0.10* / −0.31 | −0.06* / −0.29 | −0.28 | 0.95 |
| HPLC | bnn - none | −0.08 / −0.12 | −0.01 / −0.11 | −0.31* / −0.43 | −0.15 / −0.27 | 0.01 | 0.98 |
| OER plate | bnn - none | 0.01 / −0.07 | −0.09 / −0.22 | −0.08* / −0.19 | −0.17* / −0.27 | −0.04 | 1.00 |
| Branin | gauss - none | −0.25 / −3.47 | −0.11* / −1.92 | −0.14* / −2.14 | −0.09* / −1.45 | −2.17 | 0.93 |
| Levy | gauss - none | 0.06 / −0.02 | −0.03 / −0.19 | −0.04 / −0.27 | −0.12* / −0.18 | −0.05 | 0.98 |
| Styblinski-Tang | gauss - none | 0.01 / 0.01 | 0.04* / 0.03 | −0.04 / −0.04 | 0.01 / 0.00 | −0.00 | 0.98 |

### CrabNet v2 in eV

| Strategy | n | rank noise: mean best MAE (SD) | picked (mean) | none | gauss | median wall time (s) |
|---|---|---|---|---|---|---|
| Random | 20 | 0.3650 (0.0095) | 0.3666 | 0.3650 | 0.3650 | <1 |
| Grid | 20 | 0.3928 (0.0226) | 0.3940 | 0.3928 | 0.3928 | <1 |
| Sobol | 20 | 0.3647 (0.0098) | 0.3683 | 0.3647 | 0.3647 | <1 |
| LHS | 20 | 0.3646 (0.0104) | 0.3670 | 0.3646 | 0.3646 | <1 |
| GA | 20 | 0.3622 (0.0126) | 0.3658 | 0.3589 | 0.3610 | <1 |
| Ax | 20 | 0.3441 (0.0104) | 0.3486 | 0.3382 | 0.3424 | 10705 |
| Ax + SAASBO | 20 | 0.3460 (0.0096) | 0.3520 | 0.3373 | 0.3436 | 6857 |
| BoFire | 20 | 0.3478 (0.0108) | 0.3521 | 0.3455 | 0.3530 | 1125 |

Reference: 0.2957 eV (best of the study 0.3160, of 16,384 Sobol points 0.3419, of the surrogate at the deposited sets 0.2957); best measured set mean 0.3458 eV; median of random search 0.3650 eV.

### SAASBO check (paired by seed)

SAASBO assumes that only a few inputs matter; Styblinski-Tang is a sum of 23 identical one-dimensional terms, so every input matters equally. Intervals: 10,000 bootstrap resamples of the seeds.

| Benchmark | noise | SAASBO minus | mean difference in gain (95% interval) | seeds where SAASBO is better | Wilcoxon p |
|---|---|---|---|---|---|
| CrabNet v2 | rank | Ax | −0.03 (−0.10 to 0.04) | 9 of 20 | 0.6 |
| CrabNet v2 | rank | BoFire | 0.03 (−0.06 to 0.11) | 10 of 20 | 0.62 |
| CrabNet v2 | rank | Random | 0.27 (0.19 to 0.36) | 19 of 20 | 5.7e−06 |
| CrabNet v2 | none | Ax | 0.01 (−0.06 to 0.08) | 11 of 20 | 0.9 |
| CrabNet v2 | none | BoFire | 0.12 (0.01 to 0.22) | 16 of 20 | 0.053 |
| CrabNet v2 | none | Random | 0.40 (0.31 to 0.48) | 19 of 20 | 3.8e−06 |
| CrabNet v2 | gauss | Ax | −0.02 (−0.10 to 0.08) | 8 of 20 | 0.45 |
| CrabNet v2 | gauss | BoFire | 0.14 (0.02 to 0.25) | 14 of 20 | 0.053 |
| CrabNet v2 | gauss | Random | 0.31 (0.22 to 0.39) | 18 of 20 | 1.3e−05 |
| Styblinski-Tang | gauss | Ax | −0.17 (−0.22 to −0.12) | 2 of 20 | 6.3e−05 |
| Styblinski-Tang | gauss | BoFire | −0.13 (−0.19 to −0.06) | 4 of 20 | 0.0014 |
| Styblinski-Tang | gauss | Random | 0.11 (0.04 to 0.18) | 14 of 20 | 0.011 |
| Styblinski-Tang | none | Ax | −0.09 (−0.14 to −0.04) | 3 of 20 | 0.0027 |
| Styblinski-Tang | none | BoFire | −0.08 (−0.14 to −0.02) | 4 of 20 | 0.019 |
| Styblinski-Tang | none | Random | 0.14 (0.08 to 0.21) | 16 of 20 | 0.00085 |

### Inputs that carry the variance of the surrogate's MAE

Noise-free MAE at train_frac = 1 over feasible uniform random sets. First-order share Var(E[y | x_i]) / Var(y) from 20 quantile bins (levels for categorical inputs) on 200,000 sets; total share E[(y - y_i)^2] / (2 Var(y)) on 20,000 sets, where y_i redraws x_i given the other inputs (uniform within its bounds and the native constraints). First-order shares sum to 0.90; 2 inputs reach 50% and 5 reach 80%. `pos_scaler` has a first-order share but almost no total effect because the constraint emb_scaler + pos_scaler <= 1 ties it to emb_scaler. `python optimizer_benchmark.py importance OUT_DIR` (with BENCH_DIR holding the forests).

| Input | first-order share | total share |
|---|---|---|
| alpha | 0.411 | 0.492 |
| criterion | 0.155 | 0.197 |
| emb_scaler | 0.157 | 0.158 |
| epochs_step | 0.074 | 0.097 |
| N | 0.014 | 0.056 |
| betas1 | 0.015 | 0.049 |
| batch_size | 0.027 | 0.042 |
| pos_scaler | 0.040 | 0.003 |
| weight_decay | 0.001 | 0.003 |
| d_model | 0.001 | 0.003 |
| dim_feedforward | 0.000 | 0.002 |
| k | 0.001 | 0.002 |
| fudge | 0.000 | 0.002 |
| eps | 0.000 | 0.001 |
| betas2 | 0.005 | 0.001 |
| out_hidden4 | 0.000 | 0.001 |
| dropout | 0.000 | 0.001 |
| pe_resolution | 0.000 | 0.001 |
| lr | 0.000 | 0.001 |
| ple_resolution | 0.000 | 0.001 |
| heads | 0.000 | 0.000 |
| elem_prop | 0.000 | 0.000 |
| bias | 0.000 | 0.000 |

### Multi-fidelity and multi-objective tests

Rank noise on MAE and runtime (mae_rank and runtime_rank drawn independently for every evaluation), noise-free scoring, 20 matched seeds per strategy; intervals: 2,000 bootstrap resamples of the seeds, paired by seed for differences. Multi-fidelity: every evaluation costs the noise-free A100 runtime that the runtime surrogate predicts at its train_frac; each campaign runs until it has spent B = 8,948 s (2.49 GPU hours), 50 x the median runtime at train_frac = 1 of 4,000 feasible random sets (179.0 s). The recommended set is the best observation at the highest train_frac evaluated; the best set at any fidelity is the lowest noise-free MAE at train_frac = 1 among all sets a campaign evaluated, which no optimizer could pick without running it at full fidelity.

| Strategy | campaigns | MAE of the recommended set (eV) | minus random | best set at any fidelity (eV) | minus random | runs at 1 / 1/3 / 1/9 |
|---|---|---|---|---|---|---|
| Random | 20 | 0.369 (0.364 to 0.373) |  | 0.368 (0.363 to 0.373) |  | 40.4 / 0.0 / 0.0 |
| BoFire, train_frac = 1 | 20 | 0.364 (0.355 to 0.374) | −0.004 (−0.016 to 0.008) | 0.361 (0.352 to 0.370) | −0.007 (−0.019 to 0.006) | 32.5 / 0.0 / 0.0 |
| BoFire multi-fidelity | 20 | 0.382 (0.360 to 0.410) | 0.013 (−0.009 to 0.042) | 0.349 (0.342 to 0.358) | −0.019 (−0.028 to −0.010) | 9.8 / 6.0 / 89.5 |
| Hyperband (Optuna) | 20 | 0.367 (0.362 to 0.372) | −0.002 (−0.007 to 0.003) | 0.362 (0.357 to 0.366) | −0.006 (−0.011 to −0.002) | 17.5 / 31.4 / 49.8 |
| TPE + Hyperband (Optuna) | 20 | 0.362 (0.356 to 0.367) | −0.007 (−0.015 to 0.001) | 0.357 (0.352 to 0.362) | −0.011 (−0.017 to −0.004) | 18.9 / 27.6 / 38.0 |
| Screening at 1/9, then 1 | 20 | 0.360 (0.355 to 0.364) | −0.009 (−0.015 to −0.004) | 0.357 (0.354 to 0.361) | −0.011 (−0.016 to −0.006) | 15.0 / 0.0 / 148.9 |

Multi-objective: MAE and log10 runtime at train_frac = 1, both minimized, 50 evaluations. Hypervolume of the noise-free points, as a share of the best known front's (30 points: the surrogate at the 41,543 feasible deposited sets and every point evaluated in the test, 19 of them from deposited sets). Reference point MAE 0.6534 eV and log10 runtime 2.9187 (829 s): the worst values of the deposited sets' front plus 10% of its range.

| Strategy | campaigns | share of the best known hypervolume (95% interval) | minus BoFire MOBO |
|---|---|---|---|
| Random | 20 | 0.65 (0.64 to 0.67) | −0.124 (−0.147 to −0.099) |
| Sobol | 20 | 0.66 (0.64 to 0.67) | −0.118 (−0.134 to −0.101) |
| NSGA-II (pymoo) | 20 | 0.66 (0.64 to 0.68) | −0.116 (−0.143 to −0.088) |
| BoFire MOBO (qLogNEHVI) | 20 | 0.78 (0.75 to 0.80) |  |

Failed campaigns (they keep their last recommendation): `crabnet_mf/rank/bofire_mf/14` after 113 evaluations, 81% of the budget (ModelFittingError: All attempts to fit the model have failed.); `crabnet_mf/rank/bofire_mf/3` after 87 evaluations, 66% of the budget (ModelFittingError: All attempts to fit the model have failed.); `crabnet_mf/rank/bofire_mf/7` after 106 evaluations, 93% of the budget (ModelFittingError: All attempts to fit the model have failed.); `crabnet_mf/rank/bofire_mf/9` after 82 evaluations, 76% of the budget (ModelFittingError: All attempts to fit the model have failed.)

How well runs at train_frac = 1/9 and 1/3 rank sets as at full fidelity was measured with paired training runs: `../paired_fidelity/` (Figure 3 of the manuscript).

### Reference values (benchmark units)

`reference` is y_ref of the gain; `random_median` is R. `dataset_measured_best` is the best measured value in the dataset (CrabNet: best mean MAE of a set run at train_frac >= 0.99), shown for scale only.

| benchmark        | direction   |   reference |   random_median |   study_best |   sobol_16384_best |   dataset_emulated_best |   dataset_measured_best |   known_optimum |
|:-----------------|:------------|------------:|----------------:|-------------:|-------------------:|------------------------:|------------------------:|----------------:|
| crabnet          | minimize    |     0.2957  |          0.365  |       0.316  |             0.3419 |                  0.2957 |                  0.3458 |       nan       |
| particle_packing | maximize    |     0.5634  |          0.5609 |       0.5634 |             0.5616 |                nan      |                nan      |       nan       |
| fullerenes       | maximize    |     0.9509  |          0.9429 |       0.9509 |             0.9499 |                  0.9471 |                  0.9531 |       nan       |
| suzuki_i         | maximize    |    87.46    |         75.02   |      87.46   |            84.6    |                 87.25   |                 98.7    |       nan       |
| hplc             | maximize    |  2558       |       2171      |    2558      |          2428      |               2283      |               2570      |       nan       |
| oer_plate_3496   | minimize    |     0.3407  |          0.3582 |       0.3407 |             0.3566 |                  0.3434 |                  0.3402 |       nan       |
| branin           | minimize    |     0.3979  |          1.12   |       0.398  |             0.3998 |                nan      |                nan      |         0.3979  |
| levy             | minimize    |     1.5e-32 |         10.16   |       0.2645 |             1.019  |                nan      |                nan      |         1.5e-32 |
| styblinski_tang  | minimize    |  -900.8     |       -367.3    |    -655.1    |          -534.8    |                nan      |                nan      |      -900.8     |

### Failed campaigns

| Campaign | Evaluations before the failure | Error |
|---|---|---|
| `particle_packing/none/bofire/18` | 33 | botorch.exceptions.errors.ModelFittingError: All attempts to fit the model have failed. |
| `particle_packing/none/bofire/9` | 43 | botorch.exceptions.errors.ModelFittingError: All attempts to fit the model have failed. |

A failed campaign keeps its evaluations and its best value is carried forward to 50 evaluations.

## Design

- **Campaigns.** 9 benchmarks, 8 strategies, 20 campaigns per strategy (seeds 0 to
  19), every campaign once with the benchmark's own noise and once without; CrabNet
  also with constant Gaussian noise. 3,040 campaigns of 50 evaluations each.
- **Budget.** 50 evaluations; the model-based methods (Ax, Ax + SAASBO, BoFire) start
  from 10 initial points (Sobol for Ax, BoFire's `RandomStrategy` for BoFire), then
  propose one point at a time.
- **Seeds.** Seed `s` fixes the design, the initial points and the method's own random
  state, and is shared by all methods, benchmarks and noise settings. On CrabNet and
  particle packing the noise of evaluation `i` of campaign `s` comes from
  `numpy.random.default_rng([1000 s + i, 2023])`, so the same evaluation number sees
  the same noise draw in every method and noise setting. The Olympus test functions
  seed NumPy's global generator with `1000 s + i` of the first point of each batch
  (batches of 10 for the designs and the GA, single points for the model-based
  methods). The Olympus emulators draw their network weights from TensorFlow's
  unseeded generator: the draws are logged but would not repeat on a rerun, and the
  noise-free value (the mean of 100 draws) carries a Monte Carlo error of about a tenth
  of the noise standard deviation.
- **Scoring.** Every evaluation logs the value the optimizer saw and the noise-free
  value. A campaign is scored by the best noise-free value among its 50 points
  ("found"); the tables also give the noise-free value of the point a user would pick,
  the best observed one ("picked").

## Benchmarks

| Benchmark | Dim. | Variables | Constraints | Objectives (used first) | Noise | Noise ratio | Fidelity | Source |
|---|---|---|---|---|---|---|---|---|
| CrabNet v2 (this work) | 23 | 10 continuous, 10 integer, 3 categorical (2, 2 and 3 levels) | betas1 <= betas2; emb_scaler + pos_scaler <= 1 | MAE (min); RMSE, runtime, model size | heteroskedastic, from measured repeats (rank-conditioned surrogate) | 0.091 | `train_frac` (fixed at 1) | computational: 173,203 CrabNet trainings, monotone gradient boosting surrogate |
| Particle packing | 8 | 8 continuous | std1 <= std2 <= std3; comp1 + comp2 <= 1 | FBA packing fraction (max); LS packing fraction, runtimes | heteroskedastic, from simulated repeats (rank-conditioned surrogate) | 6.0 | particle count, box safety factor (fixed at 1,000 and 2.0) | simulated, random-forest surrogate |
| Olympus `fullerenes` | 3 | 3 continuous | none | mole fraction of the product (max) | BNN emulator, one weight draw | 0.084 | none | experimental (246 points), BNN emulator |
| Olympus `suzuki_i` | 4 | 3 continuous, 1 categorical (8 ligands) | none | yield (max); turnover number | BNN emulator | 0.29 | none | experimental (89), BNN emulator |
| Olympus `hplc` | 6 | 6 continuous | none | peak area (max) | BNN emulator | 0.074 | none | experimental (1,386), BNN emulator |
| Olympus `oer_plate_3496` | 5 | 5 continuous (6 metal loadings) | loadings sum to 1 | overpotential (min) | BNN emulator | 0.097 | none | experimental (2,121), BNN emulator |
| Branin | 2 | 2 continuous | none | min | Gaussian, 10% of SD | 0.10 | none | analytic |
| Levy | 6 | 6 continuous | none | min | Gaussian, 10% of SD | 0.10 | none | analytic |
| Styblinski-Tang | 23 | 23 continuous | none | min | Gaussian, 10% of SD | 0.10 | none | analytic |

Noise ratio: root-mean-square deviation of the benchmark's own noise from the noise-free
value (500 feasible Sobol points), divided by the standard deviation of the noise-free
value over the feasible space (16,384 Sobol points). The same table in LaTeX:
`feature_table.tex`.

Why these:

- **CrabNet v2**: the monotone gradient boosting surrogate chosen with the paired runs
  (`../paired_fidelity/selection_rule.md`; scikit-learn 1.4.1.post1, fit on the runs of the
  version 2 Zenodo record, [10.5281/zenodo.25814761](https://doi.org/10.5281/zenodo.25814761);
  `surrogate_models_hgbr_mono.pkl` in version 3 of the record,
  [10.5281/zenodo.25887524](https://doi.org/10.5281/zenodo.25887524)), MAE at
  `train_frac` = 1, both native constraints. Its runtime model, the cost in the
  multi-fidelity test, is fit on log runtime. The released v1 surrogate was not used (its
  training data had the fold leak).
- **Particle packing**: this repository's other benchmark, with the published surrogate
  (Zenodo 7696165, `fba` packing fraction, rank noise `fba_rank`) at 1,000 particles
  and safety factor 2.0, the module's composition (comp3 = 1 - comp1 - comp2) and the
  dataset's ordering of the log-normal widths (std1 <= std2 <= std3).
- **Olympus `fullerenes`**: the low-dimensional (3-D) continuous emulator.
- **Olympus `suzuki_i`**: mixed variable types (8 ligands and 3 continuous conditions),
  as in CrabNet; objective yield (the first of its two targets).
- **Olympus `hplc`**: the largest unconstrained continuous emulator (6-D).
- **Olympus `oer_plate_3496`**: the only Olympus emulators with a constraint are the
  four OER plates, whose six metal loadings sum to one; plate 3496 was taken as the
  first of the four (they share the same space).
- **Branin (2-D)**: the standard low-dimensional test function.
- **Levy (6-D)**: multimodal, at the dimension of `hplc` and close to particle packing.
- **Styblinski-Tang (23-D)**: CrabNet's dimension; its optimum is off-center, so grid
  and center points get no free win.

## Strategies, constraints and mixed spaces

All strategies use their library's built-in methods and default settings; nothing is
hand-written beyond the mapping to each library's interface.

| Strategy | Library | Constraints | Categorical and integer variables |
|---|---|---|---|
| Random | NumPy | rejection: the first 50 feasible points | equal-width bins of a uniform code |
| Grid | NumPy | full-factorial grid with L levels per numeric variable (the smallest L >= 3 with at least 50 feasible points), all categorical levels, random order, first 50 feasible points; for more than 2 million grid points, 20,000 random grid points | all levels |
| Sobol | SciPy `qmc.Sobol` (scrambled), 1,024 points | rejection: the first 50 feasible points | bins |
| Latin hypercube | SciPy `qmc.LatinHypercube`, 1,024 points | rejection: the first 50 feasible points (these 50 are not stratified and behave like random points) | bins |
| GA | pymoo 0.6.2 `GA`, population 10 (the default of 100 exceeds the budget), duplicates eliminated | repair operator: sort chained order constraints, rescale sums above 1 | bins |
| Ax | Ax 1.3.1 `Client`, 10 Sobol points then the default `BOTORCH_MODULAR` generator | native linear constraints | native unordered choice parameters |
| Ax + SAASBO | same, with `SaasFullyBayesianSingleTaskGP` as the surrogate (default NUTS settings) | native | native |
| BoFire | BoFire 0.5.0 `SoboStrategy` (defaults) after 10 `RandomStrategy` points | native `LinearInequalityConstraint` | native `CategoricalInput` |

CrabNet's 10 integer hyperparameters are searched as continuous values by every
strategy and rounded before evaluation. The OER plate compositions are discrete steps
in the dataset; here the five free loads are continuous with sum <= 1 and the sixth is
one minus their sum. Particle-packing simulation failures are not modeled (the
surrogate predicts a packing fraction everywhere). Every strategy was applicable to
every benchmark.

## Noise models

- **CrabNet `rank`**: each evaluation draws `mae_rank ~ U(0, 1)`; the noise-free value is
  the surrogate at rank 0.5. **`gauss`**: the noise-free value plus Gaussian noise with a
  constant standard deviation equal to the root-mean-square deviation of the rank noise
  over 4,000 random feasible points and 16 ranks each (`rank_noise_rms` in the
  benchmark's `noise.json`, which also gives the 5th and 95th percentiles of the
  per-point standard deviation of the rank noise). For the noise ratio of the feature
  table (`references.csv`) the RMS over 500 feasible Sobol points is 0.0113 eV for `rank`
  and 0.0110 eV for `gauss`, and the standard deviation of the noise-free MAE over 16,384
  feasible Sobol points is 0.124 eV.
- **Particle packing `rank`**: `fba_rank ~ U(0, 1)`, noise-free at 0.5 (RMS 0.0179;
  per-point standard deviation 0.0076 to 0.0213). For the noise ratio: RMS 0.0162 over the
  500 Sobol points and noise-free standard deviation 0.0027 over the 16,384.
- **Olympus emulators `bnn`**: one draw of the Bayesian neural network weights, which is
  Olympus's default emulator output; noise-free: the mean of 100 draws.
- **Olympus test functions `gauss`**: Olympus `GaussianNoise` with a scale of 10% of the
  function's standard deviation over uniform random inputs.

## Gain over random search

Each benchmark has its own units and scale, so campaigns are put on one scale:

    g = (R - y) / (R - y_ref)

with `y` the campaign's best noise-free value after 50 evaluations (as a loss:
maximized objectives are negated), `R` the median of the 20 random-search campaigns on
the same benchmark and noise setting, and `y_ref` the best value known for the
benchmark: the best of the whole study, a 16,384-point scrambled Sobol sample of the
feasible space, the benchmark evaluated at its dataset's points (CrabNet: the 41,543
deposited v2 hyperparameter sets at `train_frac` = 1; Olympus emulators: their dataset
points) and, for the test functions, the known optimum. `g = 0` is the median random
campaign and `g = 1` reaches the best known value; `g` can be negative.

## Files

In this folder:

| File | Contents |
|---|---|
| `results/campaigns.csv` | one row per campaign: benchmark, noise, strategy, seed, best noise-free value after 50 evaluations, gain, gain of the point a user would pick, wall time, failure |
| `results/rankings.csv` | per benchmark, noise setting and strategy: mean gain with 95% bootstrap interval, rank with interval, probability of rank 1, best values in benchmark units |
| `results/separation.csv` | per benchmark and noise setting: epsilon squared, eta squared, Kruskal-Wallis p, strategy pairs that differ |
| `results/agreement.csv` | Spearman correlation of the strategies' mean gains for every pair of benchmarks, with bootstrap intervals |
| `results/noise_effect.csv` | paired change in gain with noise for every benchmark and strategy (CrabNet also rank against Gaussian noise) |
| `results/references.csv` | reference values, random-search medians, noise sizes |
| `results/summary.json` | Kendall's W, ranking correlations with and without noise, failed campaigns, definitions |
| `results/evaluations.csv.gz` | every evaluation: observed and noise-free value, attempt, wall time, constraint violation (parameters are in the logs on ORC) |
| `results/saasbo_check.csv` | SAASBO's gain minus that of Ax, BoFire and random search, paired by seed, on CrabNet and Styblinski-Tang, with bootstrap intervals and Wilcoxon p (from `tools/fill.py`) |
| `results/importance.csv`, `results/importance.json` | first-order and total variance shares of each input for the surrogate's noise-free MAE at train_frac = 1 (`importance` mode of `optimizer_benchmark.py`) |
| `results/crabnet_mf_summary.csv`, `results/crabnet_mf_campaigns.csv`, `results/crabnet_mf_curves.csv` | multi-fidelity test: per strategy the MAE of the recommended set and of the best set at any fidelity, with paired differences; per campaign the runs at each train_frac, GPU time spent and failures; mean curve over GPU time |
| `results/crabnet_mo_summary.csv`, `results/crabnet_mo_campaigns.csv`, `results/crabnet_mo_hypervolume_curves.csv`, `results/crabnet_mo_best_front.csv` | multi-objective test: hypervolume share per strategy and campaign, its mean over evaluations, and the best known front |
| `results/crabnet_mf_mo.json`, `results/crabnet_mf_mo_evaluations.csv.gz` | budget, reference point, campaign counts and failures of both tests; every evaluation with its parameters |
| `results/text_values.json` | the numbers `tools/fill.py` puts into the drop-in text and the summary, and the check of each claim the text makes |
| `manuscript_section4_optimizers.tex` | drop-in paragraph and figure environments for Section 4 |
| `feature_table.tex` | the benchmark table |
| `response_reviewer2_utility.tex` | draft answer to Reviewer 2's point on practical utility |

Figures, in `reports/crabnet_hyperparameter_immi/figures/` (PDF and PNG):
`optimizer_crabnet_convergence` (CrabNet in eV; replaces Figure 5),
`optimizer_comparison` (gain over random, agreement, effect of noise; Figure 6),
`optimizer_crabnet_mf_mo` (multi-fidelity and multi-objective tests; Figure 7) and
`optimizer_convergence` (gain against evaluations for every benchmark).

On ORC (not in git), the CrabNet campaigns on the monotone surrogate, which the paper reports,
are in `~/matsci_runs/runs/54-52871509481/optbench/`: `optimizer_benchmark_mono` (the eight
strategies; the other eight benchmarks are copied from the study below), `optimizer_benchmark_mfmo_mono`
and `optimizer_benchmark_mfmo_mono_3x` (multi-fidelity and multi-objective tests, the second at
three times the budget), with the forests in `forests_hgbr_mono/` (31 MB for MAE, 0.4 MB for log
runtime). They have the layout of the study on the v2 random forest, in
`~/matsci_runs/optimizer_benchmark/`:

| Path | Size | Contents |
|---|---|---|
| `results/task_*.jsonl` (522 files) | 66 MB | every evaluation of every campaign with its parameters, observed and noise-free values, attempt and wall time; reference rows; completion and failure records. The campaign key `benchmark/noise/strategy/seed` gives the seed |
| `logs/` (524 files) | 1 MB | Slurm output of every task and `watch.log` |
| `collected/` | about 15 MB | output of `collect`, including `evaluations.csv.gz` with the parameters |
| `manifest.json`, `timing.json` | small | task list (campaigns per array task) and timing |
| `forests/crabnet/`, `forests/crabnet_runtime/`, `forests/particle_packing/` | 544 MB, 543 MB, 1.5 GB | the random forests as NumPy arrays (v2 MAE, v2 A100 runtime and particle packing; 21.9, 21.9 and 59.8 million nodes) |
| `particle_packing/surrogate_models.pkl` | 3.7 GB | the Zenodo 7696165 surrogate |
| `env/main.sif`, `main_optuna.sif`, `olympus.sif`, `export.sif`, `export14.sif` | 697, 741, 396, 144, 145 MB | containers (`main_optuna.sif` adds Optuna 5.1.0 for the multi-fidelity test) |

The multi-fidelity and multi-objective tests are in `~/matsci_runs/optimizer_benchmark_mfmo/`
(`results/`, `logs/`, `collected/`, `manifest.json`, `timing.json` and `budget.json`, the
GPU-time budget; `env` and `forests` link to the folders above).

Versions: Python 3.12.16, NumPy 2.4.6, SciPy 1.18.1, pandas 3.1.2, PyTorch 2.14.0 (CPU),
GPyTorch 1.16, BoTorch 0.18.1, Ax 1.3.1, BoFire 0.5.0, pymoo 0.6.2, Optuna 5.1.0; Olympus at commit
`440b6b5` with Python 3.7.17, NumPy 1.18.5, TensorFlow 1.15.5 and TensorFlow
Probability 0.8.0.

## Running, resuming and collecting on ORC

The containers are single files (home is near its 2-million-file limit):

    bash scripts/crabnet_hyperparameter/optimizer_benchmark_orc.sh setup      # login node, once
    bash scripts/crabnet_hyperparameter/optimizer_benchmark_orc.sh export     # forests -> .npy (CRABNET_PKL=...)
    bash scripts/crabnet_hyperparameter/optimizer_benchmark_orc.sh manifest timing   # then: timing, manifest full
    bash scripts/crabnet_hyperparameter/optimizer_benchmark_orc.sh submit     # safe to repeat
    bash scripts/crabnet_hyperparameter/optimizer_benchmark_orc.sh status
    bash scripts/crabnet_hyperparameter/optimizer_benchmark_orc.sh collect    # tables and figures

Each Slurm array task runs a group of campaigns for under an hour on the preemptable
standby QOS, logs every evaluation as it happens, stops before its limit and requeues
itself. A model-based campaign resumes from its log (the logged evaluations are
replayed into Ax or BoFire); the fast strategies rerun from the start. `submit` sends
every task that has unfinished campaigns and is not queued, so it also catches
preempted, cancelled or failed tasks.

ORC note (29 December 2026): tasks that Slurm requeued, and new tasks placed on node
cs-1-1, were held with "user env retrieval failed". The job script therefore no longer
requeues itself; `submit` cancels held tasks and sends every unfinished task as a new
job, `watch` runs `submit` every 5 minutes from a login node, and `EXCLUDE=cs-1-1` keeps
tasks off that node. Two BoFire campaigns failed in the library (see Results); a
method failure ends the campaign and is recorded, an infrastructure error fails the
task so that `submit` resends it.

## Updating the results

When `status` reports all campaigns done (the watch loop then stops by itself), run
`collect` from a checkout of this branch's head (an ORC worktree can be moved, once
nothing runs from it, with `git fetch origin <branch>` and `git checkout --detach
FETCH_HEAD`).

    bash scripts/crabnet_hyperparameter/optimizer_benchmark_orc.sh collect        # on ORC
    cd reports/crabnet_hyperparameter_immi/revision/optimizer_comparison
    bash tools/fetch.sh                       # tables, figures and evaluations from ORC
    python tools/fill.py results .            # drop-in text from templates/
    python tools/make_readme.py results README.md templates/summary.md "collected <date>"

The multi-fidelity and multi-objective tests have their own study folder and container:

    export BENCH_DIR=~/matsci_runs/optimizer_benchmark_mfmo SIF=main_optuna.sif CPUS=4 EXCLUDE=cs-1-1
    bash scripts/crabnet_hyperparameter/optimizer_benchmark_orc.sh manifest mfmo_timing   # then: timing, manifest mfmo_full
    bash scripts/crabnet_hyperparameter/optimizer_benchmark_orc.sh submit                 # or watch
    bash scripts/crabnet_hyperparameter/optimizer_benchmark_orc.sh collect_mfmo           # on ORC
    bash tools/fetch.sh mfmo && python tools/fill.py results . ../..                       # here

With the third argument, `fill.py` also puts the filled text into `manuscript.tex` and
`response-to-reviewers.tex`. It describes BoFire's multi-fidelity strategy only once all
20 of its campaigns are collected, and the figure shows only strategies with 20. Section 4
of the manuscript was shortened by hand after the last run with the third argument (to fit
the journal's word limit; the detail moved to supplementary Sections S-8 and S-9), so a new
run with it would put the longer text back: run `fill.py` without it and edit the
manuscript by hand, or shorten the templates first. The figures are redrawn from the
committed results, without the campaigns, with
`python scripts/crabnet_hyperparameter/optimizer_benchmark.py plot RESULTS_DIR FIG_DIR`.

`fill.py` fills the numbers of the drop-in text and of the plain-language summary
(`templates/summary.md`) and checks each qualitative claim they make (for example that
CrabNet separates the strategies less sharply than every Olympus benchmark). It prints a
warning for any claim the new numbers no longer support; rewrite that sentence in the
template and run both steps again. The checks are in `results/text_values.json`.
