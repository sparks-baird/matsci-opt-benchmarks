# Statistics of the full v2 design for the manuscript, read from full/results_v2.csv
# (written by rerun.py collect) and the v1 CSV. On a login node, after collect:
#   RERUN_DIR=~/crabnet_rerun python stats_full.py > stats.txt

import os

import numpy as np
import pandas as pd
from scipy.stats import skew, spearmanr

d = os.path.join(os.environ["RERUN_DIR"], "full")
t = pd.read_csv(f"{d}/results_v2.csv")
v1 = pd.read_csv(os.path.join(os.environ["RERUN_DIR"], "sobol_regression.csv"))
t["v1_run_mae"] = v1.loc[t["v1_row"], "mae"].to_numpy()
t["v1_run_rmse"] = v1.loc[t["v1_row"], "rmse"].to_numpy()
t["v1_run_runtime"] = v1.loc[t["v1_row"], "runtime"].to_numpy()
print(f"runs {len(t)}, sets {t['set_id'].nunique()}, repeats per set mean {t.groupby('set_id').size().mean():.2f}")
print(f"model_size equal to v1 for {(t['model_size'] == t['v1_model_size']).mean():.4%} of runs")
for c in ["mae", "rmse"]:
    print(f"per-run {c}: v2 {t[c].min():.3f} to {t[c].max():.3f} eV (median {t[c].median():.3f}); "
          f"v1 same runs {t['v1_run_' + c].min():.3f} to {t['v1_run_' + c].max():.3f} (median {t['v1_run_' + c].median():.3f})")
print(f"per-run v2/v1 ratio: MAE median {(t['mae'] / t['v1_run_mae']).median():.3f}, "
      f"RMSE median {(t['rmse'] / t['v1_run_rmse']).median():.3f}; v2 MAE > v1 MAE for {(t['mae'] > t['v1_run_mae']).mean():.1%} of runs")
g = t.groupby("gpu")["runtime"]
print("runtime by GPU [s]:\n", pd.DataFrame({"runs": g.size(), "median": g.median(), "p5": g.quantile(0.05),
      "p95": g.quantile(0.95), "max": g.max(), "total_gpu_days": g.sum() / 86400}).round(1).to_string())
print(f"v2 runtime {t['runtime'].min():.1f} to {t['runtime'].max():.0f} s, runs over 1 h: {(t['runtime'] > 3600).sum()}; "
      f"v1 same runs {t['v1_run_runtime'].min():.1f} to {t['v1_run_runtime'].max():.0f} s, over 1 h: {(t['v1_run_runtime'] > 3600).sum()}")
s = t.groupby("set_id").agg(mae=("mae", "mean"), rmse=("rmse", "mean"), runtime=("runtime", "mean"),
                            model_size=("model_size", "first"), v1_mae=("v1_mae", "first"),
                            v1_rmse=("v1_rmse", "first"), v1_runtime=("v1_runtime", "first"),
                            train_frac=("train_frac", "first"), n=("mae", "size"))
r = lambda a, b: spearmanr(s[a], s[b])[0]
print("set-mean Spearman, v2: mae-rmse %.3f, mae-runtime %.3f, rmse-runtime %.3f, size-mae %.3f, size-rmse %.3f, size-runtime %.3f"
      % (r("mae", "rmse"), r("mae", "runtime"), r("rmse", "runtime"), r("model_size", "mae"), r("model_size", "rmse"), r("model_size", "runtime")))
print("set-mean Spearman, v2 accuracy with v1 runtime: mae %.3f, rmse %.3f; v1 for reference: mae-rmse %.3f, mae-runtime %.3f, rmse-runtime %.3f"
      % (r("mae", "v1_runtime"), r("rmse", "v1_runtime"), r("v1_mae", "v1_rmse"), r("v1_mae", "v1_runtime"), r("v1_rmse", "v1_runtime")))
print("set-mean Spearman v2 vs v1: mae %.3f, rmse %.3f, runtime %.3f" % (r("mae", "v1_mae"), r("rmse", "v1_rmse"), r("runtime", "v1_runtime")))

def n_pareto(x, y):  # sets not dominated when minimizing both
    best, n = np.inf, 0
    for yi in np.asarray(y)[np.lexsort((y, x))]:
        if yi < best:
            n, best = n + 1, yi
    return n

print("Pareto sets: v2 mae-runtime %d, rmse-runtime %d; v2 accuracy with v1 runtime %d, %d; v1 %d, %d"
      % (n_pareto(s["mae"], s["runtime"]), n_pareto(s["rmse"], s["runtime"]), n_pareto(s["mae"], s["v1_runtime"]),
         n_pareto(s["rmse"], s["v1_runtime"]), n_pareto(s["v1_mae"], s["v1_runtime"]), n_pareto(s["v1_rmse"], s["v1_runtime"])))
for c in ["mae", "rmse"]:
    b = s[c].idxmin()
    print(f"best set by v2 {c}: set {b}, v2 {s.loc[b, c]:.3f}, v1 {s.loc[b, 'v1_' + c]:.3f}, train_frac {s.loc[b, 'train_frac']:.3f}, "
          f"rank in v1 {int(s['v1_' + c].rank().loc[b])}; best v1 set {s['v1_' + c].idxmin()}: v1 {s['v1_' + c].min():.3f}, "
          f"v2 {s.loc[s['v1_' + c].idxmin(), c]:.3f}")
print(f"v2 set-mean MAE: min {s['mae'].min():.3f}, 5th pct {s['mae'].quantile(0.05):.3f}, median {s['mae'].median():.3f}, max {s['mae'].max():.3f}")
for lo, hi in [(0.01, 0.1), (0.1, 0.3), (0.3, 0.7), (0.7, 1.01)]:
    m = (s["train_frac"] >= lo) & (s["train_frac"] < hi)
    print(f"train_frac [{lo}, {hi}): {m.sum()} sets, median v2/v1 MAE {(s.loc[m, 'mae'] / s.loc[m, 'v1_mae']).median():.3f}, "
          f"median v2 MAE {s.loc[m, 'mae'].median():.3f}, v1 {s.loc[m, 'v1_mae'].median():.3f}")
rep = t[t.groupby("set_id")["set_id"].transform("size") >= 2]
for c, unit in [("mae", "eV"), ("runtime", "s"), ("v1_run_mae", "eV"), ("v1_run_runtime", "s")]:
    gs = rep.groupby("set_id")[c]
    sd, mu = gs.std(), gs.mean()
    z = (rep[c] - gs.transform("mean")) / gs.transform("std")
    print(f"repeat SD of {c} ({len(sd)} sets with 2+ repeats): p5 {sd.quantile(0.05):.4f}, median {sd.median():.4f}, "
          f"p95 {sd.quantile(0.95):.4f} {unit}, p95/p5 {sd.quantile(0.95) / sd.quantile(0.05):.0f}; Spearman(SD, mean) {spearmanr(sd, mu)[0]:.2f}; "
          f"skewness of standardized residuals {skew(z.dropna()):.2f}")
