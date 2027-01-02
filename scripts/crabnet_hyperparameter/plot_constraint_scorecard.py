"""Response-surface scorecard of the Materials Project comparison (SI Fig. S-2, letter
Figure R1), drawn from ``constraint_duck_test_metrics.csv``.

``constraint_duck_test.py`` writes the table and runs this script at its end; run it on
its own to redraw the figure without the surrogate or the Materials Project data. Drawn
at the text width of the response letter (15.9 cm), so the lettering prints at 7.5 to
8 pt there and in the supplementary information.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig_dir = Path(__file__).resolve().parents[2] / "reports" / "crabnet_hyperparameter_immi" / "figures"
min_active = 3  # as in constraint_duck_test.py
metrics = pd.read_csv(fig_dir / "constraint_duck_test_metrics.csv")

blue, orange, aqua = "#2a78d6", "#eb6834", "#1baf7a"
ink, ink2, rule = "#0b0b0b", "#52514e", "#c3c2b7"
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.edgecolor": rule,
        "axes.linewidth": 0.8,
        "xtick.color": ink2,
        "ytick.color": ink2,
        "axes.labelcolor": ink,
        "text.color": ink,
        "grid.color": "#e1e0d9",
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
nice = {
    "mae": "MAE",
    "rmse": "RMSE",
    "runtime": "runtime",
    "model_size": "model size",
    "E_form": "formation energy",
    "E_hull": "energy above hull",
    "E_gap": "band gap",
    "density": "density",
    "magnetization": "magnetization",
}
mp = metrics[metrics["family"] == "MP"]
card_rows = [
    ("CrabNet no constraint", "CrabNet,\nno constraint", ["mae", "runtime", "model_size"], "cube"),
    ("CrabNet sum ≤ 1", "CrabNet,\nsum ≤ 1", ["mae", "runtime", "model_size"], "comp"),
    ("CrabNet on MP alloys", "CrabNet on MP\nalloy comps.", ["mae", "runtime", "model_size"], "mpin"),
] + [(d, d, list(mp.loc[mp["dataset"] == d, "target"]), "mp") for d in mp["dataset"].unique()]  # fmt: skip
marker = {
    "cube": dict(mfc="white", mec=blue),
    "comp": dict(mfc=blue, mec=blue),
    "mpin": dict(mfc=aqua, mec=aqua),
    "mp": dict(mfc=orange, mec=orange),
}
# the three assignments of alloy elements to inputs are one row: mean and range
m = metrics.assign(dataset=metrics["dataset"].str.replace(r"(?<=alloys) \d$", "", regex=True))
cols = ["r2_hgb", "lin_share", "n_eff", "nn_autocorr", "within_share"]
agg = m.groupby(["dataset", "target"])[cols].agg(["mean", "min", "max"])
card = pd.DataFrame(
    [{"key": key, "group": group, "kind": kind, "target": t} for key, group, targets, kind in card_rows for t in targets]
)
columns = [
    ("r2_hgb", "predictability\n(CV R\u00b2)", (-0.1, 1.05), [0, 0.5, 1]),
    ("lin_share", "linear share\nof R\u00b2", (0, 1.05), [0, 0.5, 1]),
    ("n_eff", "effective\ninputs of 20", (0, 20), [0, 10, 20]),
    ("nn_autocorr", "smoothness", (-0.1, 1.05), [0, 0.5, 1]),
    ("within_share", "variance at\nfixed input", (0, 1), [0, 0.5, 1]),
]
fig, axs = plt.subplots(1, len(columns), figsize=(15.9 / 2.54, 4.0), sharey=True, layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.07)
mp_rows = card["kind"].eq("mp").to_numpy()
for ax, (col, label, lim, ticks) in zip(axs, columns):
    vals, lo_, hi_ = (np.array([agg.loc[(r.key, r.target), (col, s)] for r in card.itertuples()]) for s in ("mean", "min", "max"))
    band = vals[mp_rows & np.isfinite(vals)]
    ax.axvspan(band.min(), band.max(), color=orange, alpha=0.1, lw=0)
    for i, r in enumerate(card.itertuples()):
        if r.kind == "mpin":
            ax.plot([lo_[i], hi_[i]], [i, i], color=aqua, lw=1.5, solid_capstyle="round")
        ax.plot(vals[i], i, "o", ms=4.5, mew=1.2, **marker[r.kind])
    for b in card.index[card["key"].ne(card["key"].shift())][1:]:
        ax.axhline(b - 0.5, color=rule, lw=0.6)
    ax.set_xlim(*lim)
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_xlabel(label)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
axs[0].set_yticks(range(len(card)), [nice[t] for t in card["target"]])
axs[0].tick_params(axis="y", length=0)
axs[0].invert_yaxis()
# group names to the left of the output names
for key, rows in card.groupby("key", sort=False).groups.items():
    axs[0].annotate(card.loc[rows[0], "group"], xy=(0, np.mean(rows)), xycoords=("axes fraction", "data"), xytext=(-76, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=7.5, fontweight="bold", linespacing=1.1)  # fmt: skip
fig.legend(
    handles=[
        plt.Line2D([], [], ls="", marker="o", mew=1.2, **marker["cube"], label="surrogate, no constraint"),
        plt.Line2D([], [], ls="", marker="o", mew=1.2, **marker["comp"], label=f"surrogate, sum ≤ 1 (≥{min_active} active)"),
        plt.Line2D([], [], color=aqua, marker="o", mew=1.2, **marker["mpin"], label="surrogate on MP alloy compositions (mean, range)"),
        plt.Line2D([], [], ls="", marker="o", mew=1.2, **marker["mp"], label=f"Materials Project, ≥{min_active} elements"),
        plt.Rectangle((0, 0), 1, 1, color=orange, alpha=0.2, label="range of the MP data sets"),
    ],
    loc="outside lower center",
    ncol=2,
    columnspacing=1.5,
)
fig.savefig(fig_dir / "constraint_duck_test_scorecard.pdf")
fig.savefig(fig_dir / "constraint_duck_test_scorecard.png", dpi=300)
