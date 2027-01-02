"""Plot Pareto fronts for the CrabNet hyperparameter benchmark dataset (v2).

Two multi-panel figures are produced, one subplot per objective pair
(MAE, RMSE, runtime, model size -> six pairwise combinations), and
``pareto_fronts`` puts them in one figure, the raw data above the surrogate
(Figure 2 of the article):

* ``pareto_surrogate`` -- objectives predicted by the surrogate passed with ``--surrogate``
  (in the article the monotone gradient boosting model, ``surrogate_models_hgbr_mono.pkl``)
  evaluated at the median noise percentile (rank = 0.5) for every unique hyperparameter set.
* ``pareto_rawdata`` -- objectives taken directly from the v2 runs, averaged over the
  repeated evaluations of each hyperparameter set. Runtime is averaged over the runs on
  A100 GPUs only (all but 34 runs).

All four objectives are minimized, so the Pareto front is the lower-left
frontier of each scatter. Each panel gives the Spearman rank correlation
between the two objectives and the number of sets on the front.

A third figure, ``pareto_mae_rmse_zoom``, zooms into the low-error corner of
MAE vs RMSE for the repeat-averaged sets, the individual runs, and the
surrogate, with points colored and marked by loss function (``criterion``) and the
region dominated by the Pareto front shaded. The numbers behind the figures go to
``revision/analysis/pareto_summary.json``.

Usage (from the repository root)::

    python scripts/crabnet_hyperparameter/plot_pareto_fronts.py \
        --surrogate /path/to/surrogate_models_hgbr_mono.pkl

Optional arguments::

    --data PATH      v2 table (default: the parquet in data/processed)
    --out-dir DIR    directory to write the figures into
    --sample N       evaluate only N random hyperparameter sets (faster)
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.switch_backend("Agg")  # non-interactive backend for headless figure export
# drawn at the printed width so the lettering prints at 7.5 to 8 pt: text width of the journal
# template (372 pt) for Figure 2, text width of the supplementary information (16.2 cm) for the zoom
W = 372 / 72.27
W_SI = 16.2 / 2.54
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
MINUS = str.maketrans("-", "\u2212")
SUP = str.maketrans("-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")  # superscripts at full size
POW10 = plt.FuncFormatter(lambda v, _: "10" + f"{np.log10(v):.0f}".translate(SUP))  # log-axis labels

# --------------------------------------------------------------------------- #
# Paths / constants
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "crabnet_hyperparameter_immi" / "figures"
DEFAULT_DATA = (
    REPO_ROOT / "data" / "processed" / "crabnet_hyperparameter" / "crabnet_hyperparameter_v2.parquet"
)
SUMMARY = (
    REPO_ROOT / "reports" / "crabnet_hyperparameter_immi" / "revision" / "analysis" / "pareto_summary.json"
)
A100 = "NVIDIA A100-SXM4-80GB"

NUMERIC = [
    "N", "alpha", "d_model", "dim_feedforward", "dropout", "emb_scaler", "eps",
    "epochs_step", "fudge", "heads", "k", "lr", "pe_resolution", "ple_resolution",
    "pos_scaler", "weight_decay", "batch_size", "out_hidden4", "betas1", "betas2",
    "train_frac",
]  # fmt: skip
# 26 surrogate inputs (fit_surrogates_v2.py); the *_rank column is appended for the
# mae / rmse / runtime models
FEATURES = NUMERIC + [
    "bias", "use_RobustL1", "elem_prop_magpie", "elem_prop_mat2vec", "elem_prop_onehot",
]  # fmt: skip
HP_COLUMNS = NUMERIC + ["bias", "criterion", "elem_prop"]

OBJECTIVES = ["mae", "rmse", "runtime", "model_size"]
OBJ_LABELS = {
    "mae": "MAE (eV)",
    "rmse": "RMSE (eV)",
    "runtime": "A100 runtime (s)",
    "model_size": "parameters (10\u2076)",
}
RANK_COL = {"mae": "mae_rank", "rmse": "rmse_rank", "runtime": "runtime_rank"}

# Low-error corner shown in the MAE vs RMSE zoom figure [eV]; set from the data in main
ZOOM_MAE = (0.0, 1.0)
ZOOM_RMSE = (0.0, 1.0)
LOSS_COLORS = {"RobustL1": "#2a78d6", "RobustL2": "#eb6834"}
LOSS_MARKERS = {"RobustL1": "o", "RobustL2": "^"}
INK = "#0b0b0b"


# --------------------------------------------------------------------------- #
# Feature construction / prediction
# --------------------------------------------------------------------------- #
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the 26 surrogate input columns (in fit order) from raw rows."""
    X = pd.DataFrame(index=df.index)
    for col in NUMERIC:
        X[col] = df[col].astype(float)
    X["bias"] = df["bias"].astype(int)
    X["use_RobustL1"] = (df["criterion"] == "RobustL1").astype(int)
    for elem in ("magpie", "mat2vec", "onehot"):
        X[f"elem_prop_{elem}"] = (df["elem_prop"] == elem).astype(int)
    return X[FEATURES]


def surrogate_predict(
    models, features: pd.DataFrame, rank: float = 0.5
) -> pd.DataFrame:
    """Predict all four objectives at a fixed noise percentile ``rank``."""
    preds = {}
    for obj in OBJECTIVES:
        X = features.assign(**{RANK_COL[obj]: rank}) if obj in RANK_COL else features
        preds[obj] = models[obj].predict(X[models[obj].feature_names_in_])
    return pd.DataFrame(preds, index=features.index)


def repeat_average(df: pd.DataFrame) -> pd.DataFrame:
    """Average objectives over the repeats of each set (runtime: A100 runs only)."""
    grouped = df.groupby("set_id", sort=True)
    reps = grouped[HP_COLUMNS].first()
    means = grouped[["mae", "rmse", "model_size"]].mean()
    means["runtime"] = df[df["gpu"] == A100].groupby("set_id")["runtime"].mean()
    return pd.concat([reps, means[OBJECTIVES]], axis=1).reset_index()


# --------------------------------------------------------------------------- #
# Pareto front
# --------------------------------------------------------------------------- #
def pareto_mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Boolean mask of Pareto-optimal points when minimizing both ``x`` and ``y``."""
    order = np.lexsort((y, x))  # sort by x asc, ties broken by y asc
    mask = np.zeros(len(x), dtype=bool)
    best_y = np.inf
    for idx in order:
        if y[idx] < best_y:
            mask[idx] = True
            best_y = y[idx]
    return mask


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def _use_log(values: np.ndarray) -> bool:
    v = values[values > 0]
    return v.size > 0 and (v.max() / v.min() > 20)


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def plot_panels(fig, data: pd.DataFrame, part: str) -> dict:
    """Draw a 2x3 grid of pairwise objective scatters with Pareto fronts into ``fig``,
    a figure or subfigure W wide and 2.8 in tall.

    ``part`` is the part label of the grid, drawn above the first panel. Each panel
    gives the Spearman correlation and the number of sets on the front in a band
    added above the data.
    """
    pairs = list(combinations(OBJECTIVES, 2))
    stats = {}
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.135, top=0.93, wspace=0.52, hspace=0.52)
    axes = axes.ravel()
    for ax, (ox, oy) in zip(axes, pairs):
        x = data[ox].to_numpy(dtype=float)
        y = data[oy].to_numpy(dtype=float)
        if ox == "model_size":
            x = x / 1e6
        if oy == "model_size":
            y = y / 1e6
        finite = np.isfinite(x) & np.isfinite(y)
        x, y = x[finite], y[finite]

        ax.scatter(x, y, s=1, c="#9ecae1", alpha=0.35, edgecolors="none", rasterized=True)
        mask = pareto_mask(x, y)
        fx, fy = x[mask], y[mask]
        line_order = np.argsort(fx)
        ax.plot(fx[line_order], fy[line_order], "-", color="#d62728", lw=0.8, zorder=5)
        ax.scatter(fx, fy, s=5, c="#d62728", edgecolors="k", linewidths=0.3, zorder=6)

        if _use_log(x):
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(POW10)
        if _use_log(y):
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(POW10)
        lo, hi = ax.get_ylim()
        if ax.get_yscale() == "log":
            ax.set_ylim(lo, hi * (hi / lo) ** 0.24)
        else:
            ax.set_ylim(lo, hi + 0.24 * (hi - lo))
        ax.set_xlabel(OBJ_LABELS[ox], labelpad=1.5)
        ax.set_ylabel(OBJ_LABELS[oy], labelpad=1.5)
        rho = _spearman(x, y)
        stats[f"{ox}-{oy}"] = {"spearman": rho, "n_front": int(mask.sum())}
        ax.text(0.03, 0.97, f"$\\rho$ = {rho:.2f}".translate(MINUS) + f", n = {mask.sum()}",
                transform=ax.transAxes, ha="left", va="top", fontsize=7.5)
        ax.grid(True, which="major", ls=":", lw=0.4, alpha=0.6)
        ax.tick_params(pad=2)
    axes[0].set_title(part, loc="left", fontweight="bold", fontsize=8, pad=3, x=-0.33)
    return stats


def save(fig, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):  # PDF: vector version for print-quality submission
        fig.savefig(out_stem.with_suffix(f".{ext}"), dpi=300)
        print(f"  wrote {out_stem.with_suffix(f'.{ext}')}")
    plt.close(fig)


def plot_mae_rmse_zoom(
    raw: pd.DataFrame, runs: pd.DataFrame, surrogate: pd.DataFrame, out_stem: Path
) -> dict:
    """Zoom into the low-error corner of MAE vs RMSE, marked by loss function.

    Panel (a) is the full repeat-averaged scatter with the zoom window drawn on
    it; panels (b) to (d) show the window for the repeat-averaged sets, the
    individual runs and the surrogate. The Pareto front is computed over all
    points, and in the zoomed panels the region it dominates is shaded. The
    Spearman correlation is computed over the points shown in each panel.
    """
    panels = [("(a)", raw, False), ("(b)", raw, True), ("(c)", runs, True), ("(d)", surrogate, True)]
    rng = np.random.default_rng(0)
    stats = {}
    fig, axes = plt.subplots(2, 2, figsize=(W_SI, 5.6))
    fig.subplots_adjust(left=0.085, right=0.975, bottom=0.135, top=0.95, wspace=0.26, hspace=0.34)
    for ax, (label, data, zoom) in zip(axes.ravel(), panels):
        x = data["mae"].to_numpy(dtype=float)
        y = data["rmse"].to_numpy(dtype=float)
        loss = data["criterion"].to_numpy()
        front = pareto_mask(x, y)
        shown = np.ones(len(x), dtype=bool)
        if zoom:
            shown = (
                (x >= ZOOM_MAE[0])
                & (x <= ZOOM_MAE[1])
                & (y >= ZOOM_RMSE[0])
                & (y <= ZOOM_RMSE[1])
            )
        # shuffle, and draw the two loss functions in alternating chunks so that
        # neither is always drawn on top
        idx = rng.permutation(np.flatnonzero(shown))
        for chunk in np.array_split(idx, 20):
            for name, color in LOSS_COLORS.items():
                sel = chunk[loss[chunk] == name]
                ax.scatter(
                    x[sel],
                    y[sel],
                    s=7 if zoom else 1,
                    marker=LOSS_MARKERS[name] if zoom else "o",
                    c=color,
                    alpha=0.6 if zoom else 0.3,
                    edgecolors="none",
                    rasterized=True,
                    zorder=2,
                )
        if zoom:
            ax.set_xlim(ZOOM_MAE)
            ax.set_ylim(ZOOM_RMSE)
        else:
            ax.add_patch(
                plt.Rectangle(
                    (ZOOM_MAE[0], ZOOM_RMSE[0]),
                    ZOOM_MAE[1] - ZOOM_MAE[0],
                    ZOOM_RMSE[1] - ZOOM_RMSE[0],
                    fill=False,
                    ec=INK,
                    lw=0.8,
                    zorder=6,
                )
            )
            # the two loss functions form two bands: label them directly
            for name, (tx, ty) in {"RobustL1": (0.5, 1.37), "RobustL2": (0.86, 1.08)}.items():
                ax.text(tx, ty, name, color=LOSS_COLORS[name], fontsize=8, ha="center",
                        rotation=0, zorder=7)
        xlim, ylim = ax.get_xlim(), ax.get_ylim()

        order = np.argsort(x[front])
        fx, fy = x[front][order], y[front][order]
        if zoom:
            # staircase boundary of the region dominated by the front
            sx = np.concatenate([[fx[0]], np.repeat(fx, 2)[1:], [xlim[1]]])
            sy = np.concatenate([[ylim[1]], np.repeat(fy, 2)])
            ax.fill(
                np.append(sx, xlim[1]),
                np.append(sy, ylim[1]),
                color="#ebeae5",
                lw=0,
                zorder=0.5,
            )
            ax.plot(sx, sy, color=INK, lw=0.8, zorder=1.8)
        ax.scatter(
            fx, fy, s=16, c=INK, edgecolors="white", linewidths=0.6, zorder=5
        )
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

        rho = _spearman(x[shown], y[shown])
        stats[label] = {"n_front": int(front.sum()), "spearman_shown": rho, "n_shown": int(shown.sum()), "front_mae": fx.tolist(), "front_rmse": fy.tolist()}
        ax.text(0.03, 0.97, f"$\\rho$ = {rho:.2f}".translate(MINUS) + f", n = {front.sum()}",
                transform=ax.transAxes, ha="left", va="top", fontsize=8,
                bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.85), zorder=8)
        ax.set_title(label, loc="left", fontweight="bold", fontsize=8, pad=7, x=-0.13)
        ax.set_xlabel(OBJ_LABELS["mae"])
        ax.set_ylabel(OBJ_LABELS["rmse"])
        ax.grid(True, color="#e1e0d9", lw=0.4)

    handles = [
        plt.Line2D(
            [], [], ls="", marker=LOSS_MARKERS[name], ms=4, mfc=color, mec="none",
            label=f"{name} loss",
        )
        for name, color in LOSS_COLORS.items()
    ] + [
        plt.Line2D(
            [], [], color=INK, lw=0.8, marker="o", ms=4, mec="white",
            label="Pareto front",
        ),
        plt.Rectangle((0, 0), 1, 1, fc="#ebeae5", ec="none", label="dominated region"),
        plt.Rectangle((0, 0), 1, 1, fill=False, ec=INK, lw=0.8, label="zoom window"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, handlelength=1.6,
               columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png = out_stem.with_suffix(".png")
    pdf = out_stem.with_suffix(".pdf")
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"  wrote {png}")
    print(f"  wrote {pdf}")
    return stats


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    global ZOOM_MAE, ZOOM_RMSE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--surrogate", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="evaluate only N random hyperparameter sets",
    )
    args = parser.parse_args(argv)

    print("Loading inputs ...")
    df = pd.read_parquet(args.data)
    models = joblib.load(args.surrogate)
    for m in models.values():
        m.n_jobs = 1  # reproducible tree sums
    print(f"  raw runs: {len(df):,}")

    print("Averaging repeats ...")
    raw = repeat_average(df)
    if args.sample and args.sample < len(raw):
        raw = raw.sample(args.sample, random_state=0).reset_index(drop=True)
    print(f"  unique hyperparameter sets: {len(raw):,}")

    print("Evaluating surrogate at median percentile (rank=0.5) ...")
    feats = build_features(raw)
    surrogate = surrogate_predict(models, feats, rank=0.5)
    surrogate = pd.concat([raw[["set_id"] + HP_COLUMNS], surrogate], axis=1)

    summary = {"n_sets": len(raw)}
    print("Plotting raw-data Pareto fronts ...")
    fig = plt.figure(figsize=(W, 2.8))
    summary["rawdata"] = plot_panels(fig, raw, "(a)")
    save(fig, args.out_dir / "pareto_rawdata")
    print("Plotting surrogate-model Pareto fronts ...")
    fig = plt.figure(figsize=(W, 2.8))
    summary["surrogate"] = plot_panels(fig, surrogate, "(b)")
    save(fig, args.out_dir / "pareto_surrogate")
    print("Plotting both in one figure (Figure 2) ...")
    fig = plt.figure(figsize=(W, 5.6))
    top, bottom = fig.subfigures(2, 1)
    plot_panels(top, raw, "(a)")
    plot_panels(bottom, surrogate, "(b)")
    save(fig, args.out_dir / "pareto_fronts")
    summary["max_abs_spearman_difference"] = max(
        abs(summary["rawdata"][k]["spearman"] - summary["surrogate"][k]["spearman"])
        for k in summary["rawdata"]
    )

    # zoom window: the same span as the v1 figure, anchored just below the best single run
    m0 = np.floor((df["mae"].min() - 0.005) * 100) / 100
    r0 = np.floor((df["rmse"].min() - 0.005) * 100) / 100
    ZOOM_MAE = (m0, m0 + 0.07)
    ZOOM_RMSE = (r0, r0 + 0.17)
    print(f"Plotting MAE vs RMSE low-error zoom {ZOOM_MAE} {ZOOM_RMSE} ...")
    summary["zoom"] = plot_mae_rmse_zoom(
        raw, df, surrogate, args.out_dir / "pareto_mae_rmse_zoom"
    )
    summary["zoom"]["window_mae"] = ZOOM_MAE
    summary["zoom"]["window_rmse"] = ZOOM_RMSE
    best = raw.nsmallest(5, "mae")[["set_id", "mae", "rmse", "criterion", "train_frac"]]
    summary["best_sets_by_mae"] = best.to_dict("records")
    best = raw.nsmallest(5, "rmse")[["set_id", "mae", "rmse", "criterion", "train_frac"]]
    summary["best_sets_by_rmse"] = best.to_dict("records")
    loss = raw.groupby("criterion")[["mae", "rmse"]].min()
    summary["best_by_loss"] = loss.to_dict("index")
    SUMMARY.write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
