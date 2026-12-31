# Surrogate selection rule

Written on 2026-12-31 before any paired-run result was analyzed and before any optimizer
campaign was run on a new surrogate. The rule is applied once, to the paired runs that are
finished when it is applied, and its result decides the surrogate used for the paper.
Optimizer results play no part in it.

## Candidates

All are fit on the 173,203 version 2 runs only (no paired runs), on the 26 inputs plus the
percentile rank, as in the released files.

| Name | Model |
|---|---|
| `rf` | released v2 random forest (`surrogate_models.pkl` of the version 2 Zenodo record) |
| `hgbr` | released v2 gradient boosting (`surrogate_models_hgbr_opt.pkl` of the same record) |
| `hgbr_mono` | the released gradient boosting settings, with MAE and RMSE constrained to decrease and runtime to increase with `train_frac`, and each output to increase with its own percentile rank |

## Criteria (MAE is the objective of the campaigns; lower is better for each)

MAE criteria use every finished paired run (A100 or, while the A100s are taken by their
owners, CPU nodes with the same code and environment); runtime uses the A100 runs only.

1. Held-out error over the whole space: mean absolute error of predicted MAE over all v2
   runs, `GroupKFold(5)` by hyperparameter set (the folds of `fit_surrogates_v2.py`).
2. Held-out error among the best sets: the same, over the runs of the best 10% of sets by
   measured set-mean MAE.
3. Paired runs, values: mean absolute error between the predicted MAE (rank 0.5) and the
   measured mean of the repeats, over the random group and the three fidelities.
4. Paired runs, values among good sets: the same over the good sets that the candidate did
   not pick, since a surrogate's own picks are biased against it (winner's curse): `rf` on
   the 125 sets picked by `hgbr`, and `hgbr` and `hgbr_mono` on the 125 sets picked by `rf`.
5. Paired runs, rankings across fidelities: mean absolute difference between the measured
   and the surrogate's Spearman correlation of set-mean MAE at `train_frac` = 1/9 and 1/3
   with that at 1, in the random group and in the good group (four correlations). The
   surrogate's correlation is computed like the measured one, from one random-rank draw
   per measured run, averaged over 50 simulations.
6. Paired runs, runtime: mean absolute error of log10 runtime over the A100 runs.
7. Paired runs, noise: mean absolute log ratio of the surrogate's to the measured median
   within-set standard deviation of MAE, per group (random, good) and fidelity (six
   ratios), over sets with at least two repeats. The surrogate's standard deviation comes
   from random-rank draws, one per measured run.

## Rule

Rank the candidates on each criterion (1 = best) and add the ranks. The lowest sum wins.
If the published `hgbr` is within 1 of the lowest sum, choose `hgbr`, since it needs no new
surrogate file; otherwise, on a tie, prefer `rf`, then `hgbr_mono`.
