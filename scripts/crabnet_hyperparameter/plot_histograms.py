"""Histogram figure and data checks for the v2 CrabNet benchmark dataset.

Reads the v2 table (``data/processed/crabnet_hyperparameter/crabnet_hyperparameter_v2
.parquet``, or ``CRABNET_DATA``) and the superseded v1 table ``sobol_regression.csv``
(Zenodo 10.5281/zenodo.7694268, path in ``CRABNET_V1``) and writes
``histograms_panel.pdf/.png`` plus ``revision/analysis/data_checks.json``. Runtime
statistics use the runs on A100 GPUs only (all but 34 runs).
"""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
FIG_DIR = REPO / "reports" / "crabnet_hyperparameter_immi" / "figures"
OUT_DIR = REPO / "reports" / "crabnet_hyperparameter_immi" / "revision" / "analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA = os.environ.get(
    "CRABNET_DATA",
    REPO / "data" / "processed" / "crabnet_hyperparameter" / "crabnet_hyperparameter_v2.parquet",
)
V1 = os.environ["CRABNET_V1"]
A100 = "NVIDIA A100-SXM4-80GB"
N_GENERATED = 2**16  # points the v1 design generated; not all were scheduled

df = pd.read_parquet(DATA)
v1 = pd.read_csv(V1)
df["v1_mae"] = v1.loc[df["v1_row"], "mae"].to_numpy()
df["v1_rmse"] = v1.loc[df["v1_row"], "rmse"].to_numpy()
a100 = df[df["gpu"] == A100]
repeats = df.groupby("set_id").size()
rep_counts = repeats.value_counts().sort_index()
sets = df.groupby("set_id")[["mae", "rmse", "v1_mae", "v1_rmse", "train_frac"]].mean()


# ---------------------------------------------------------------- data checks
def spread(x):
    return {
        "min": x.min(),
        "p1": x.quantile(0.01),
        "median": x.median(),
        "mean": x.mean(),
        "p99": x.quantile(0.99),
        "max": x.max(),
        "log10_max_over_min": np.log10(x.max() / x.min()),
    }


checks = {
    "n_runs": len(df),
    "n_sets": len(repeats),
    "n_nan_values": int(df.drop(columns="runtime_rank").isna().sum().sum()),
    "runs_by_gpu": df["gpu"].value_counts().to_dict(),
    "repeats_per_set": {
        "mean": repeats.mean(),
        "min": int(repeats.min()),
        "max": int(repeats.max()),
        "histogram": {int(k): int(v) for k, v in rep_counts.items()},
    },
    # points scheduled and the completion share are estimated from the run record in
    # make_si.py (supplementary Section S-3); dividing by all generated points understates both
    "v1_design": {
        "generated_points": N_GENERATED,
        "completed_v1_runs": len(v1),
        "v1_runs_dropped_train_frac_below_0.01": int((v1["train_frac"] < 0.01).sum()),
    },
    "constraints": {
        "betas1_le_betas2_violations": int((df.betas1 > df.betas2).sum()),
        "emb_plus_pos_le_1_violations": int((df.emb_scaler + df.pos_scaler > 1).sum()),
    },
    "objectives_per_run": {
        "mae": spread(df["mae"]),
        "rmse": spread(df["rmse"]),
        "runtime_a100": spread(a100["runtime"]),
        "model_size": spread(df["model_size"]),
    },
    "runtime_a100_runs_above_3600_s": int((a100["runtime"] > 3600).sum()),
    "runtime_by_gpu": {
        gpu: {
            "runs": len(g),
            "median_s": g["runtime"].median(),
            "max_s": g["runtime"].max(),
            "gpu_days": g["runtime"].sum() / 86400,
            "median_ratio_to_v1_2080ti": (g["runtime"] / g["v1_runtime"]).median(),
        }
        for gpu, g in df.groupby("gpu")
    },
    "v1_runtime_2080ti_gpu_days": v1["runtime"].sum() / 86400,
    "median_mae_by_fold": [df[f"fold{k}_mae"].median() for k in range(5)],
}
ratio_run = df["mae"] / df["v1_mae"]
ratio_set = sets["mae"] / sets["v1_mae"]
n5 = int(round(0.05 * len(sets)))
best_v1 = set(sets["v1_mae"].nsmallest(n5).index)
best_v2 = set(sets["mae"].nsmallest(n5).index)
v2_rank = sets["mae"].rank(method="min")
v1_rank = sets["v1_mae"].rank(method="min")
best_v1_set, best_v2_set = sets["v1_mae"].idxmin(), sets["mae"].idxmin()
bins = pd.cut(sets["train_frac"], [0, 0.1, 0.3, 0.7, 1.01], right=False)
checks["v2_vs_v1"] = {
    "median_ratio_mae_per_run": ratio_run.median(),
    "median_ratio_mae_per_set": ratio_set.median(),
    "median_ratio_rmse_per_run": (df["rmse"] / df["v1_rmse"]).median(),
    "median_ratio_rmse_per_set": (sets["rmse"] / sets["v1_rmse"]).median(),
    "fraction_runs_v2_mae_above_v1": (df["mae"] > df["v1_mae"]).mean(),
    "spearman_set_mae": spearmanr(sets["mae"], sets["v1_mae"])[0],
    "spearman_set_rmse": spearmanr(sets["rmse"], sets["v1_rmse"])[0],
    "best_5pct_n_sets": n5,
    "best_5pct_overlap": len(best_v1 & best_v2),
    "best_v1_set": {
        "set_id": int(best_v1_set),
        "v1_mae": sets.loc[best_v1_set, "v1_mae"],
        "v2_mae": sets.loc[best_v1_set, "mae"],
        "rank_in_v2": int(v2_rank[best_v1_set]),
    },
    "best_v2_set": {
        "set_id": int(best_v2_set),
        "v2_mae": sets.loc[best_v2_set, "mae"],
        "v1_mae": sets.loc[best_v2_set, "v1_mae"],
        "rank_in_v1": int(v1_rank[best_v2_set]),
        "v2_rmse": sets.loc[best_v2_set, "rmse"],
        "train_frac": sets.loc[best_v2_set, "train_frac"],
    },
    "best_set_mae": {"v1": sets["v1_mae"].min(), "v2": sets["mae"].min()},
    "best_set_rmse": {
        "v1": sets["v1_rmse"].min(),
        "v2": sets["rmse"].min(),
        "v2_set_id": int(sets["rmse"].idxmin()),
    },
    "median_ratio_mae_per_set_by_train_frac": {
        str(k): {"n_sets": len(g), "median_ratio": (g["mae"] / g["v1_mae"]).median()}
        for k, g in sets.groupby(bins, observed=True)
    },
}
checks["units"] = {
    "mae_rmse": "eV, matbench_expt_gap, mean over five folds, new network per fold",
    "runtime": "seconds of wall-clock time per run (all five folds) on the GPU in 'gpu'",
    "model_size": "number of trainable parameters",
}
(OUT_DIR / "data_checks.json").write_text(json.dumps(checks, indent=2, default=float))

# ---------------------------------------------------------------- figure
# drawn at the text width of the journal template (372 pt), so it prints at 100% scale
W = 372 / 72.27
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
color = "#2a78d6"
SUP = str.maketrans("-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")  # superscripts at full size
fig, axes = plt.subplots(2, 3, figsize=(W, 3.75), layout="constrained", width_ratios=[1.1, 1, 1])
fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.06, hspace=0.08)
ax_a, ax_b, ax_c, ax_d, ax_e, ax_f = axes.ravel()

ax_a.barh(rep_counts.index, rep_counts.values, height=0.7, color=color)
kfmt = FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}")
for k, v in rep_counts.items():
    ax_a.annotate(kfmt(round(v, -2) if v >= 1000 else v), (v, k), xytext=(2, 0),
                  textcoords="offset points", va="center", fontsize=8)  # fmt: skip
ax_a.set(ylabel="repeats per set", xlabel="hyperparameter sets", yticks=range(1, 6))
ax_a.xaxis.set_major_formatter(kfmt)
ax_a.set_xlim(0, rep_counts.max() * 1.32)
ax_a.set_xticks([0, 5000, 10000, 15000])

runs_fmt = FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}")
ax_b.hist(df.mae, bins=100, color=color)
ax_b.set(xlabel="MAE (eV)", ylabel="runs")
ax_c.hist(df.rmse, bins=100, color=color)
ax_c.set(xlabel="RMSE (eV)", ylabel="runs")
for ax in (ax_b, ax_c):
    ax.yaxis.set_major_formatter(runs_fmt)

# runtime spans about three decades, so both axes are logarithmic
rt = a100["runtime"]
log_bins = np.logspace(np.log10(rt.min()), np.log10(rt.max()), 61)
ax_d.hist(rt, bins=log_bins, color=color)
ax_d.set(xscale="log", yscale="log", xlabel="runtime on one A100 (s)", ylabel="runs")
for axis in (ax_d.xaxis, ax_d.yaxis):
    axis.set_major_locator(LogLocator(base=10))
    axis.set_major_formatter(FuncFormatter(lambda v, _: "10" + f"{np.log10(v):.0f}".translate(SUP)))
    axis.set_minor_formatter(NullFormatter())
ax_d.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
ax_d.yaxis.set_minor_locator(LogLocator(base=10, subs=[]))
ax_d.set_ylim(0.7, None)

ax_e.hist(df.model_size / 1e6, bins=100, color=color)
ax_e.set(xlabel="model size (10\u2076 parameters)", ylabel="runs")
ax_e.yaxis.set_major_formatter(runs_fmt)

lim = (0.15, 1.25)
ax_f.hexbin(df.v1_mae, df.mae, gridsize=60, bins="log", cmap="Blues", mincnt=1,
            linewidths=0, extent=(*lim, *lim))  # fmt: skip
ax_f.plot(lim, lim, color="#0b0b0b", lw=0.8, ls="--")
ax_f.set(xlim=lim, ylim=lim, xlabel="v1 MAE (eV)", ylabel="v2 MAE (eV)")
ax_f.set_xticks([0.2, 0.6, 1.0])
ax_f.set_yticks([0.2, 0.6, 1.0])
ax_f.text(0.97, 0.05, "1:1", transform=ax_f.transAxes, ha="right", fontsize=8)

for ax, label in zip(axes.ravel(), "abcdef"):
    ax.set_title(f"({label})", loc="left", fontweight="bold", fontsize=8, pad=3)
    if ax is not ax_f:
        ax.grid(axis="x" if ax is ax_a else "y", color="#e0e0e0", linewidth=0.5)
    ax.set_axisbelow(True)

fig.savefig(FIG_DIR / "histograms_panel.pdf")
fig.savefig(FIG_DIR / "histograms_panel.png", dpi=300)
print(json.dumps(checks["v2_vs_v1"], indent=1, default=float))
