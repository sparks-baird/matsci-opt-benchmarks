"""Tables, figures and in-text numbers of the Supplementary Information.

Every number in ``supplementary.tex`` is read from ``si/numbers.tex`` (written here, one
``\\sivaldef`` per value, also in ``si/values.json``), every table from ``si/tab_*.tex``
and every figure from ``si/fig_*.pdf`` or ``figures/``. The inputs are files committed
to this repository and files deposited on Zenodo (downloaded once into ``SI_CACHE``,
default ``~/.cache/crabnet_si``, and checked against the deposited MD5 sums).

Usage, from the repository root::

    python reports/crabnet_hyperparameter_immi/make_si.py design  # needs ax-platform 0.2.10
    python reports/crabnet_hyperparameter_immi/make_si.py cv      # held-out predictions
    python reports/crabnet_hyperparameter_immi/make_si.py         # numbers, tables, figures

``design`` regenerates the version 1 design with the Ax release that was current when
version 1 ran (``si/data/v1_design.csv.gz``). ``cv`` refits the deposited monotone
surrogates in five folds grouped by hyperparameter set (``si/data/cv_heldout.parquet``).
Both outputs are committed, so the last command is enough to rebuild the SI. It was run
with Python 3.12, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.4.1.post1, SciPy 1.17.1
and Matplotlib 3.11.2; ``design`` with Python 3.10, ax-platform 0.2.10, BoTorch 0.8.0
and PyTorch 1.13.1.
"""

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SI = HERE / "si"
DATA = SI / "data"
DATA.mkdir(parents=True, exist_ok=True)
CACHE = Path(os.environ.get("SI_CACHE", "~/.cache/crabnet_si")).expanduser()
MODE = sys.argv[1] if len(sys.argv) > 1 else "build"

# Zenodo records: version 1 (superseded), version 3 (version 2 files plus the paired runs)
RECORDS = {"v1": "7694268", "v2": "25814761", "v3": "25887524"}
MD5 = {
    ("v1", "sobol_regression.csv"): "93aed0708e992c908386195bf4e1fafb",
    ("v3", "surrogate_models_hgbr_mono.pkl"): "9ea4165cc976ff8dd4ed90230da4d0f1",
    ("v3", "paired_fidelity_runs.csv"): "eb1b307ef36e5703a2fd16e93899bf2c",
    ("v3", "paired_fidelity_sets.csv"): "e218514873bd8d1ef450c64cb9c4e41e",
}


def deposited(version, name):
    """Path of a deposited file, downloaded into the cache on first use."""
    path = CACHE / version / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://zenodo.org/records/{RECORDS[version]}/files/{name}?download=1"
        urllib.request.urlretrieve(url, path)
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    assert md5 == MD5[(version, name)], f"{path}: MD5 {md5} does not match the record"
    return path


V2_TABLE = ROOT / "data/processed/crabnet_hyperparameter/crabnet_hyperparameter_v2.parquet"
A100 = "NVIDIA A100-SXM4-80GB"
HP = [
    "N", "alpha", "d_model", "dim_feedforward", "dropout", "emb_scaler", "eps",
    "epochs_step", "fudge", "heads", "k", "lr", "pe_resolution", "ple_resolution",
    "pos_scaler", "weight_decay", "batch_size", "out_hidden4", "betas1", "betas2",
    "bias", "criterion", "elem_prop", "train_frac",
]  # fmt: skip
FEATURES = [
    "N", "alpha", "d_model", "dim_feedforward", "dropout", "emb_scaler", "eps",
    "epochs_step", "fudge", "heads", "k", "lr", "pe_resolution", "ple_resolution",
    "pos_scaler", "weight_decay", "batch_size", "out_hidden4", "betas1", "betas2",
    "train_frac", "bias", "use_RobustL1", "elem_prop_magpie", "elem_prop_mat2vec",
    "elem_prop_onehot",
]  # fmt: skip

# search space of version 1: get_parameters() in src/.../crabnet_hyperparameter/core.py at
# release v0.2.1 (the same bounds as utils/parameters.py today)
PARAMETERS = [
    {"name": "N", "type": "range", "bounds": [1, 10]},
    {"name": "alpha", "type": "range", "bounds": [0.0, 1.0]},
    {"name": "d_model", "type": "range", "bounds": [100, 1024]},
    {"name": "dim_feedforward", "type": "range", "bounds": [1024, 4096]},
    {"name": "dropout", "type": "range", "bounds": [0.0, 1.0]},
    {"name": "emb_scaler", "type": "range", "bounds": [0.0, 1.0]},
    {"name": "eps", "type": "range", "bounds": [1e-7, 1e-4]},
    {"name": "epochs_step", "type": "range", "bounds": [5, 20]},
    {"name": "fudge", "type": "range", "bounds": [0.0, 0.1]},
    {"name": "heads", "type": "range", "bounds": [1, 10]},
    {"name": "k", "type": "range", "bounds": [2, 10]},
    {"name": "lr", "type": "range", "bounds": [1e-4, 6e-3]},
    {"name": "pe_resolution", "type": "range", "bounds": [2500, 10000]},
    {"name": "ple_resolution", "type": "range", "bounds": [2500, 10000]},
    {"name": "pos_scaler", "type": "range", "bounds": [0.0, 1.0]},
    {"name": "weight_decay", "type": "range", "bounds": [0.0, 1.0]},
    {"name": "batch_size", "type": "range", "bounds": [32, 256]},
    {"name": "out_hidden4", "type": "range", "bounds": [32, 512]},
    {"name": "betas1", "type": "range", "bounds": [0.5, 0.9999]},
    {"name": "betas2", "type": "range", "bounds": [0.5, 0.9999]},
    {"name": "bias", "type": "choice", "values": [False, True]},
    {"name": "criterion", "type": "choice", "values": ["RobustL1", "RobustL2"]},
    {"name": "elem_prop", "type": "choice", "values": ["mat2vec", "magpie", "onehot"]},
    {"name": "train_frac", "type": "range", "bounds": [0.01, 1.0]},
]
CONSTRAINTS = ["betas1 <= betas2", "emb_scaler + pos_scaler <= 1.0"]

# %% design: the version 1 design as Ax 0.2.10 returns it
if MODE == "design":
    import pandas as pd
    from importlib.metadata import version
    from ax.modelbridge.factory import get_sobol
    from ax.service.ax_client import AxClient

    assert version("ax-platform") == "0.2.10", version("ax-platform")
    # as in scripts/crabnet_hyperparameter/crabnet_hyperparameter_submitit.py (v0.2.1)
    ax_client = AxClient()
    ax_client.create_experiment(
        name="crabnet_sobol",
        parameters=PARAMETERS,
        objective_name="mae",
        minimize=True,
        parameter_constraints=CONSTRAINTS,
    )
    m = get_sobol(ax_client.experiment.search_space, fallback_to_sample_polytope=True, seed=42)
    gr = m.gen(n=2**16)
    arms = pd.DataFrame([a.parameters for a in gr.arms])
    arms["signature"] = [a.signature for a in gr.arms]
    # GeneratorRun.param_df keys the arms by the last four characters of their signature
    arms["kept_in_param_df"] = ~arms["signature"].str[-4:].duplicated(keep="last")
    arms.to_csv(DATA / "v1_design.csv.gz", index_label="arm")
    sys.exit()

import numpy as np
import pandas as pd

# %% cv: held-out predictions of the deposited monotone surrogate
if MODE == "cv":
    import joblib
    from sklearn.base import clone
    from sklearn.model_selection import GroupKFold

    models = joblib.load(deposited("v3", "surrogate_models_hgbr_mono.pkl"))
    df = pd.read_parquet(V2_TABLE)
    df["bias"] = df["bias"].astype(int)
    df["use_RobustL1"] = (df["criterion"] == "RobustL1").astype(int)
    for prop in ["magpie", "mat2vec", "onehot"]:
        df[f"elem_prop_{prop}"] = (df["elem_prop"] == prop).astype(int)
    out = pd.DataFrame({"run_id": df["run_id"].astype("int32")})
    variants = {"mae": "mae", "rmse": "rmse", "model_size": "model_size", "runtime": "runtime"}
    variants["runtime_seconds"] = "runtime"  # the same settings fit on seconds
    for name, output in variants.items():
        rows = df["gpu"] == A100 if output == "runtime" else df["run_id"] >= 0
        cols = FEATURES + ([] if output == "model_size" else [f"{output}_rank"])
        X, y, groups = df.loc[rows, cols], df.loc[rows, output], df.loc[rows, "set_id"]
        model = models[output].regressor if name == "runtime_seconds" else models[output]
        pred = pd.Series(np.nan, index=df.index, dtype="float64")
        fold = pd.Series(-1, index=df.index, dtype="int8")
        for i, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
            m = clone(model).fit(X.iloc[tr], y.iloc[tr])
            pred.loc[X.index[te]] = m.predict(X.iloc[te])
            fold.loc[X.index[te]] = i
            print(name, i, flush=True)
        out[f"pred_{name}"] = pred.astype("float32")
        out[f"fold_{name}"] = fold
    out.to_parquet(DATA / "cv_heldout.parquet", index=False)
    sys.exit()

# %% build: common settings
import ast
import re
import subprocess

import matplotlib

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")  # figures without a creation date, so rebuilds do not change them
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.stats import qmc  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": "#666666",
        "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919",
        "axes.labelcolor": "#191919", "lines.linewidth": 1.5, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    }
)  # fmt: skip
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#666666"
W_SI = 16.2 / 2.54  # text width of this document (a4paper, 2.4 cm margins); figures are drawn at their printed size
SUP = str.maketrans("-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")  # superscripts at full size
POW10 = plt.FuncFormatter(lambda v, _: "10" + f"{np.log10(v):.0f}".translate(SUP))  # log-axis labels
REV = HERE / "revision"
OPT = REV / "optimizer_comparison" / "results"
V = {}  # in-text values, written to si/numbers.tex


def put(key, value, fmt="{:,}"):
    text = fmt.format(value) if isinstance(fmt, str) else fmt(value)
    V[key] = "$-$" + text[1:] if text.startswith("-") else text
    return value


def tt(name):
    return "\\texttt{" + str(name).replace("_", "\\_") + "}"


def table(name, spec, header, rows, sub=None):
    top = [" & ".join(header) + " \\\\"]
    if sub:  # column headings under groups of three columns
        top += ["".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(header) - 1)), " & ".join(sub) + " \\\\"]
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *top, "\\midrule"]
    for r in rows:
        lines.append(r if isinstance(r, str) else " & ".join(str(c) for c in r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (SI / f"tab_{name}.tex").write_text("\n".join(lines) + "\n")


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout


def num(x, f="{:.2f}"):
    s = f.format(x)
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def pval(p):
    m, _, e = f"{p:.2g}".partition("e")
    return f"${m} \\times 10^{{{int(e)}}}$" if e else m


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


v2 = pd.read_parquet(V2_TABLE)
v1 = pd.read_csv(deposited("v1", "sobol_regression.csv"), low_memory=False)
NUM = [p["name"] for p in PARAMETERS if p["type"] == "range"]  # 20 hyperparameters and train_frac
BOUNDS = {p["name"]: p["bounds"] for p in PARAMETERS if p["type"] == "range"}
INT = [n for n, b in BOUNDS.items() if all(isinstance(x, int) for x in b)]
sets = v2.drop_duplicates("set_id").set_index("set_id").sort_index()

# %% S-1 search space
src = (ROOT / "src/matsci_opt_benchmarks/crabnet_hyperparameter/utils/parameters.py").read_text()
tree = ast.parse(src)
fn = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
DEFAULTS = next(
    ast.literal_eval(a.value)
    for a in ast.walk(fn["matbench_metric_calculator"])
    if isinstance(a, ast.Assign) and getattr(a.targets[0], "id", "") == "parameterization"
)
USER_RANGES = next(
    ast.literal_eval(a.value)
    for a in ast.walk(fn["userparam_to_crabnetparam"])
    if isinstance(a, ast.Assign) and getattr(a.targets[0], "id", "") == "crabnet_hyperparam"
)
MEANING = {
    "N": "number of attention layers",
    "alpha": "Lookahead step size",
    "d_model": "model dimension; rounded to a multiple of the (even) number of heads",
    "dim_feedforward": "width of the feed-forward sublayers",
    "dropout": "dropout probability",
    "emb_scaler": "weight of the element embedding",
    "eps": "optimizer epsilon",
    "epochs_step": "training epochs divided by four",
    "fudge": "random perturbation of element fractions in training",
    "heads": "attention heads; odd values are raised by one",
    "k": "Lookahead synchronization period",
    "lr": "learning rate",
    "pe_resolution": "resolution of the fractional encoding",
    "ple_resolution": "resolution of the log fractional encoding",
    "pos_scaler": "weight of the fractional encoding; the log encoding gets 1 minus both weights",
    "weight_decay": "weight decay",
    "batch_size": "batch size",
    "out_hidden4": "last hidden width of the output network (widths 8, 4, 2, 1 times it)",
    "betas1": "first optimizer beta",
    "betas2": "second optimizer beta",
    "bias": "CrabNet bias flag",
    "criterion": "loss function",
    "elem_prop": "element featurization",
    "train_frac": "fraction of each training fold used (fidelity)",
}


def fmt_num(x):
    if isinstance(x, bool) or isinstance(x, str):
        return tt(x)
    if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
        m, e = f"{x:.0e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$" if m != "1" else f"$10^{{{int(e)}}}$"
    return f"{x:,}" if isinstance(x, int) else f"{x:g}"


rows = []
for p in PARAMETERS:
    n = p["name"]
    if p["type"] == "range":
        kind = "int" if n in INT else "float"
        rng_txt = f"{fmt_num(p['bounds'][0])} to {fmt_num(p['bounds'][1])}"
    else:
        kind = "bool" if n == "bias" else "choice"
        rng_txt = ", ".join(tt(v) for v in p["values"])
    rows.append([tt(n), kind, rng_txt, fmt_num(DEFAULTS[n]), MEANING[n]])
table(
    "space",
    "@{}l l l l >{\\raggedright\\arraybackslash}p{0.36\\linewidth}@{}",
    ["Input", "Type", "Range", "Default", "Meaning"],
    rows,
)
put("n_numeric", len(NUM) - 1)
put("n_int", len([n for n in INT if n != "train_frac"]))
put("defaults_scaler_sum", DEFAULTS["emb_scaler"] + DEFAULTS["pos_scaler"], "{:g}")
put("fudge_user_max", USER_RANGES["fudge"][1], "{:g}")
put("fudge_max", BOUNDS["fudge"][1], "{:g}")
ok1 = (v2["betas1"] <= v2["betas2"]).all()
ok2 = (v2["emb_scaler"] + v2["pos_scaler"] <= 1 + 1e-12).all()
assert ok1 and ok2

# PseudoCrab tiers (src/matsci_opt_benchmarks/crabnet_hyperparameter/core.py) and the
# hyperparameters that userparam_to_crabnetparam (seed 50) maps x1 to xn onto
TIERS = [
    ("PseudoCrabBasic", 3, [], "none", "MAE"),
    ("PseudoCrabModerate", 5, [2], "sum", "MAE"),
    ("PseudoCrabAdvanced", 10, [2], "sum", "MAE"),
    ("PseudoCrabPerformance", 20, [2, 2, 3], "sum", "MAE, RMSE, model size, runtime"),
]
core = (ROOT / "src/matsci_opt_benchmarks/crabnet_hyperparameter/core.py").read_text()
rows = []
for name, n, cats, con, objs in TIERS:
    block = core.split(f"class {name}(PseudoCrab):")[1].split("class ")[0]
    assert f"n_float_params={n}," in block.replace(" ", "").replace("n_float_params=", "n_float_params=")
    mapped = np.random.default_rng(50).choice(list(USER_RANGES), size=n, replace=False)
    unmapped = [k for k in USER_RANGES if k not in mapped]
    rows.append(
        [
            tt(name), n, len(cats), "$\\sum x_i \\le 1$" if con == "sum" else "none", objs,
            ", ".join(tt(m) for m in mapped), len(unmapped),
        ]
    )  # fmt: skip
tier_maps = {name: set(np.random.default_rng(50).choice(list(USER_RANGES), size=n, replace=False)) for name, n, *_ in TIERS}
put("tiers_scalers_both", sum({"emb_scaler", "pos_scaler"} <= s for s in tier_maps.values()))
put("tiers_scalers_none", sum(not ({"emb_scaler", "pos_scaler"} & s) for s in tier_maps.values()))
put("tiers_betas_both", sum({"betas1", "betas2"} <= s for s in tier_maps.values()))
put("tiers_trainfrac", sum("train_frac" in s for s in tier_maps.values()))
table(
    "tiers",
    "@{}l c c l >{\\raggedright\\arraybackslash}p{0.13\\linewidth} >{\\raggedright\\arraybackslash}p{0.36\\linewidth} c@{}",
    ["Class", "$n$", "Cat.", "Constraint", "Objectives", "Inputs $x_1$ to $x_n$ set (in order)", "Fixed"],
    rows,
)

# %% S-1 design: how the version 1 points were drawn
design = pd.read_csv(DATA / "v1_design.csv.gz")
put("design_arms", len(design))
put("design_kept", int(design["kept_in_param_df"].sum()))
m = 2**16
put("kept_expected", m * (1 - (1 - 1 / m) ** m), "{:,.0f}")
put("kept_sd", np.sqrt(m * np.exp(-1) * (1 - 2 * np.exp(-1))), "{:.0f}")
u = qmc.Sobol(len(NUM), seed=0).random(2**18)
idx = {n: i for i, n in enumerate(NUM)}
ok = (u[:, idx["betas1"]] <= u[:, idx["betas2"]]) & (u[:, idx["emb_scaler"]] + u[:, idx["pos_scaler"]] <= 1)
put("acceptance", ok.mean(), "{:.3f}")
put("draws_needed", m / ok.mean(), "{:,.0f}")
put("max_draws", 10000)
ref = u[ok][: len(sets)].copy()
for n in INT:  # Ax rounds integer inputs
    lo, hi = BOUNDS[n]
    ref[:, idx[n]] = (np.round(lo + ref[:, idx[n]] * (hi - lo)) - lo) / (hi - lo)


def unit(df):
    return np.column_stack([(df[n].astype(float) - BOUNDS[n][0]) / (BOUNDS[n][1] - BOUNDS[n][0]) for n in NUM])


nn = {}
for key, X in [
    ("deposited", unit(sets)),
    ("hitandrun", unit(design[design["kept_in_param_df"]])),
    ("sobol", ref),
]:
    dist = NearestNeighbors(n_neighbors=2).fit(X).kneighbors(X)[0][:, 1]
    nn[key] = dist
    put(f"nn_{key}_median", np.median(dist), "{:.3f}")
    put(f"nn_{key}_n", len(X))
put("nn_ratio", np.median(nn["sobol"]) / np.median(nn["deposited"]), "{:.0f}")
kd = set(pd.util.hash_pandas_object(design[NUM].astype(float).round(8), index=False))
ks_ = pd.util.hash_pandas_object(sets[NUM].astype(float).round(8), index=False)
put("regen_matches", int(ks_.isin(kd).sum()))
ks = {n: stats.ks_2samp(sets[n], design.loc[design["kept_in_param_df"], n]).statistic for n in NUM}
put("ks_design_median", np.median(list(ks.values())), "{:.3f}")
put("ks_design_max", max(ks.values()), "{:.3f}")
put("ks_design_max_name", tt(max(ks, key=ks.get)), "{}")

fig, ax = plt.subplots(figsize=(3.4, 2.3))
bins = np.logspace(-3.5, 0.3, 60)
for (key, label), c in zip(
    [("deposited", "deposited sets"), ("hitandrun", "hit-and-run, regenerated"), ("sobol", "Sobol with rejection")], C
):
    ax.hist(nn[key], bins=bins, histtype="step", color=c, lw=1.5, ls={"deposited": "-", "hitandrun": "--", "sobol": ":"}[key], label=label)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(POW10)
ax.set_xlabel("distance to the nearest other point (unit cube)")
ax.set_ylabel("points")
ax.legend(loc="upper left")
fig.savefig(SI / "fig_design_nn.pdf")
plt.close(fig)

# %% S-1 tests of the sum constraint (figures/ and the scripts that wrote them)
FIG = HERE / "figures"
SCR1 = "scripts/crabnet_hyperparameter"
dm = pd.read_csv(FIG / "constraint_duck_test_metrics.csv")
PROP = {"E_form": "formation energy", "E_hull": "energy above hull", "E_gap": "band gap", "density": "density",
        "magnetization": "magnetization", "mae": "MAE", "runtime": "runtime", "model_size": "model size"}  # fmt: skip
rows, last = [], None
for _, r_ in dm.iterrows():
    fam = r_["dataset"].rsplit(" ", 1)[0] if r_["dataset"].startswith("CrabNet on") else r_["dataset"]
    if last is not None and fam != last:
        rows.append("\\midrule")
    last = fam
    ws = "" if pd.isna(r_["within_share"]) else f"{r_['within_share']:.3f}"
    rows.append([r_["dataset"].replace("≤", "$\\le$").replace("CrabNet on MP alloys", "CrabNet, alloys").replace("CrabNet no constraint", "CrabNet, box").replace("CrabNet sum", "CrabNet, sum"),
                 PROP[r_["target"]], f"{r_['n']:,}", f"{r_['r2_hgb']:.2f}", f"{r_['lin_share']:.2f}",
                 f"{r_['n_eff']:.1f}", f"{r_['top_share']:.2f}", f"{r_['nn_autocorr']:.2f}", ws])  # fmt: skip
table("constraint", "@{}llrrrrrrr@{}",
      ["Data", "Output", "$n$", "$R^2$", "Linear", "Eff.\\ inputs", "Top share", "NN corr.", "Fixed input"], rows)  # fmt: skip
mp_ = dm[dm["family"] == "MP"]
put("ct_mp_n", len(mp_))
put("ct_mp_rows_lo", mp_["n"].min())
put("ct_mp_rows_hi", mp_["n"].max())
put("ct_mp_neff_lo", mp_["n_eff"].min(), "{:.1f}")
put("ct_mp_neff_hi", mp_["n_eff"].max(), "{:.1f}")
put("ct_mp_top_hi", mp_["top_share"].max(), "{:.2f}")
dmi = dm.set_index(["dataset", "target"])
for key, ds in [("sum", "CrabNet sum ≤ 1"), ("box", "CrabNet no constraint")]:
    for o in ["mae", "runtime", "model_size"]:
        put(f"ct_{key}_{o}_neff", dmi.loc[(ds, o), "n_eff"], "{:.1f}")
    put(f"ct_{key}_mae_top", dmi.loc[(ds, "mae"), "top_share"], lambda x: f"{100 * x:.0f}\\%")
alloy_ = dm[dm["dataset"].str.startswith("CrabNet on") & (dm["target"] == "mae")]["n_eff"]
put("ct_alloy_mae_neff_lo", alloy_.min(), "{:.1f}")
put("ct_alloy_mae_neff_hi", alloy_.max(), "{:.1f}")
di = pd.read_csv(FIG / "constraint_duck_test_importance.csv").set_index(["design", "objective"])
for k_ in ["3", "4", "6", "10", "21"]:
    put(f"ct_k{k_}_mae_neff", di.loc[(k_, "mae"), "n_eff_surrogate"], "{:.1f}")
put("ct_commit", git("log", "-1", "--format=%h", "--", "reports/crabnet_hyperparameter_immi/figures/constraint_duck_test_metrics.csv").strip(), "{}")
# earlier tests on the version 1 surrogate of the HuggingFace Space
al = pd.read_csv(FIG / "alpha_log_scale_metrics.csv")
iv = pd.read_csv(FIG / "invert_inputs_metrics.csv")
cm = pd.read_csv(FIG / "composition_mappings_metrics.csv")
rows = []
for _, r_ in al[(al["design"] == "sum-to-one") & (al["objective"] == "mae")].iterrows():
    rows.append(["$\\alpha$ scale", r_["alpha_mapping"].replace(" (current)", ", used"), f"{r_['n_eff']:.1f}",
                 f"{r_['alpha_share']:.2f}", f"{r_['median']:.3f}", f"{r_['best']:.3f}"])  # fmt: skip
rows.append("\\midrule")
for _, r_ in iv[iv["objective"] == "mae"].iterrows():
    if r_["orientation"].startswith("box"):
        continue
    lab = {"current": "none (used)", "neg_alpha": "$\\alpha$", "+ neg_emb_scaler": "$\\alpha$, emb\\_scaler",
           "+ neg_epochs_step": "$\\alpha$, emb\\_scaler, epochs\\_step"}[r_["orientation"]]  # fmt: skip
    top = r_["top3"].split(",")[0]
    rows.append(["Inverted inputs", lab, f"{r_['n_eff']:.1f}", top.replace("_", "\\_").replace("%", "\\%"), f"{r_['median']:.3f}", f"{r_['best']:.3f}"])
rows.append("\\midrule")
cmm = cm[cm["objective"] == "mae"]
for fam, g in cmm.groupby("family", sort=False):
    rng_ = (lambda c, f: f"{g[c].min():{f}}-{g[c].max():{f}}" if len(g) > 1 else f"{g[c].iloc[0]:{f}}")
    rows.append(["Mapping", fam + (f" ({len(g)} seeds)" if len(g) > 1 else ""), rng_("n_eff", ".1f"), rng_("top_share", ".2f"),
                 rng_("median", ".3f"), rng_("best", ".3f")])  # fmt: skip
table("constrainttests", "@{}llrlrr@{}", ["Test", "Variant", "Eff.\\ inputs", "Top share", "Median MAE", "Best MAE"], rows)
put("ct_box_v1_mae_neff", iv.set_index(["orientation", "objective"]).loc[("box, no constraint", "mae"), "n_eff"], "{:.1f}")
for f_ in ["alpha_log_scale", "invert_inputs", "composition_mappings"]:
    put(f"ct_{f_}_n", int(re.search(r"^n_samples = ([\d_]+)", (ROOT / SCR1 / f"{f_}.py").read_text(), re.M).group(1)))
n_init_, budget_, n_forest_, n_random_ = map(int, re.search(r"^n_init, budget, n_forest, n_random = (\d+), (\d+), (\d+), (\d+)",
                                                            (ROOT / SCR1 / "capped_walk_test.py").read_text(), re.M).groups())  # fmt: skip
put("cw_budget", budget_)
put("cw_init", n_init_)
put("cw_forest_campaigns", n_forest_)
put("cw_random_campaigns", n_random_)
put("ct_crab_n", int(dmi.loc[("CrabNet sum ≤ 1", "mae"), "n"]))
put("ct_alloy_n", int(dmi.loc[("CrabNet on MP alloys 0", "mae"), "n"]))
cw = pd.read_csv(FIG / "capped_walk_test.csv")
cw50 = cw[cw["evaluations"] == 50].pivot_table(index=["setting", "problem", "cap"], columns="optimizer", values="gap_closed")
put("cw_n", len(cw50))
put("cw_forest_better", int((cw50["forest"] > cw50["random"]).sum()))
for key, ix_ in [("simplex_id", ("simplex", "CrabNet MAE, identity", "none")), ("mp_fe", ("MP compositions", "MP formation energy", "none")),
                 ("simplex_rt10", ("simplex", "CrabNet MAE, identity", "runtime cap, 10% meet it")),
                 ("mp_dens10", ("MP compositions", "MP formation energy", "density cap, 10% meet it"))]:  # fmt: skip
    put(f"cw_{key}_forest", cw50.loc[ix_, "forest"], "{:.2f}")
    put(f"cw_{key}_random", cw50.loc[ix_, "random"], "{:.2f}")
for f_ in ["constraint_duck_test_scorecard.png", "alpha_log_scale.png", "invert_inputs.png", "composition_mappings.png", "capped_walk_test.png"]:
    put("commit_" + f_.split(".")[0], git("log", "-1", "--format=%h", "--", f"reports/crabnet_hyperparameter_immi/figures/{f_}").strip(), "{}")

# %% S-2 and S-3: the two version 1 sessions and their run record
SCRIPT = "scripts/crabnet_hyperparameter/crabnet_hyperparameter_submitit.py"
setting = {}
for key, commit in [("A", "b3b5839"), ("B", "2cd002b")]:
    text = git("show", f"{commit}:{SCRIPT}")
    prod = text.split("# PRODUCTION PARAMETERS")[1]
    setting[key] = {
        "commit": commit,
        "date": git("log", "-1", "--format=%ad", "--date=format:%Y-%m-%d", commit).strip(),
        "repeats": int(re.search(r"num_repeats = (\d+)", prod).group(1)),
        "batch": int(re.search(r"batch_size = (\d+)", prod).group(1)),
        "minutes_per_run": float(re.search(r"walltime_min = int\(round\(\(([\d.]+) \* batch_size\)", prod).group(1)),
    }
    s = setting[key]
    s["walltime"] = int(round(s["minutes_per_run"] * s["batch"] + 3))
    for k in ["commit", "date", "repeats", "batch", "walltime"]:
        put(f"v1{key}_{k}", s[k], "{}" if k in ["commit", "date"] else "{:,}")
    put(f"v1{key}_minutes_per_run", s["minutes_per_run"], "{:g}")
    put(f"v1{key}_sched_per_point", s["repeats"] ** 2)
assert "partition = \"notchpeak-gpu-guest\"" in text and "slurm_mem_per_gpu=11000" in text

v1["session"] = v1["session_id"].str[:8]
v1["time"] = pd.to_datetime(v1["timestamp"], unit="s", utc=True)
sess = v1.groupby("session").agg(
    start=("time", "min"), end=("time", "max"), runs=("time", "size"), tf=("train_frac", "min")
).sort_values("start")
sess["test"] = sess["tf"] < 0.005
prod_ids = list(sess.index[~sess["test"]])
assert len(prod_ids) == 2
A, B = prod_ids
runs1 = v1[v1["session"].isin(prod_ids)].copy()
runs1["bias"] = runs1["bias"].astype(str).str.lower()
runs1["key"] = pd.util.hash_pandas_object(runs1[HP].round(12), index=False)
per = runs1.groupby("key").agg(nA=("session", lambda x: (x == A).sum()), nB=("session", lambda x: (x == B).sum()))
per = per.join(runs1.groupby("key")[HP].first())
rtA = runs1[runs1["session"] == A].groupby("key")["runtime"].mean()
per["rtA"] = rtA
assert len(per) == len(sets)
put("v1_test_runs", int(sess.loc[sess["test"], "runs"].sum()))
put("v1_test_sessions", int(sess["test"].sum()))
for key, sid in [("A", A), ("B", B)]:
    r = sess.loc[sid]
    put(f"v1{key}_start", r["start"].strftime("%Y-%m-%d %H:%M"), "{}")
    put(f"v1{key}_end", r["end"].strftime("%Y-%m-%d %H:%M"), "{}")
    put(f"v1{key}_days", (r["end"] - r["start"]).total_seconds() / 86400, "{:.1f}")
    put(f"v1{key}_runs", int(r["runs"]))
    put(f"v1{key}_points", int((per[f"n{key}"] > 0).sum()))
    put(f"v1{key}_maxper", int(per[f"n{key}"].max()))
put("v1_test_start", sess.loc[sess["test"], "start"].min().strftime("%Y-%m-%d %H:%M"), "{}")
put("v1_points", len(per))
a_done = per["nA"] > 0
both = a_done & (per["nB"] > 0)
b_only = ~a_done & (per["nB"] > 0)
put("v1_both", int(both.sum()))
put("v1_a_only", int((a_done & (per["nB"] == 0)).sum()))
put("v1_b_only", int(b_only.sum()))
p0 = (per.loc[a_done, "nB"] == 0).mean()  # a point scheduled in B that got no completed B run
n_not_a = b_only.sum() / (1 - p0)  # points scheduled but without a completed A run
D = a_done.sum() + n_not_a
put("v1_p0", p0, lambda x: f"{100 * x:.2f}\\%")
put("v1_D", D, "{:,.0f}")
put("v1_unseen", D - len(per), "{:.0f}")
put("v1_sched", 5 * D, "{:,.0f}")
put("v1A_sched", D, "{:,.0f}")
put("v1B_sched", 4 * D, "{:,.0f}")
pA = a_done.sum() / D
pB = sess.loc[B, "runs"] / (4 * D)
put("v1A_done", pA, pct)
put("v1B_done", pB, pct)
put("v1_done", (sess.loc[A, "runs"] + sess.loc[B, "runs"]) / (5 * D), pct)
put("v1_dropped", len(design) - D, "{:,.0f}")
put("v1_dropped_share", (len(design) - D) / len(design), pct)
# the submitted and first revised texts: all 65,536 points treated as scheduled five times
put("old_sched", 5 * 2**16)
put("old_done_share", (sess["runs"].sum()) / (5 * 2**16), pct)
put("old_missing_share", 1 - len(per) / 2**16, pct)
put("v1_all_runs", int(sess["runs"].sum()))

# the number of completed session-B runs of points completed in session A, against a binomial
nb = per.loc[a_done, "nB"]
pb = nb.mean() / 4
put("v1_pb_given_a", pb, pct)
obs = nb.value_counts().reindex(range(5), fill_value=0)
exp = stats.binom.pmf(range(5), 4, pb) * a_done.sum()
table(
    "binomial",
    "@{}lrrrrr@{}",
    ["Completed session B runs", "0", "1", "2", "3", "4"],
    [
        ["Points, observed"] + [f"{int(o):,}" for o in obs],
        ["Points, binomial"] + [f"{e:,.0f}" for e in exp],
    ],
)
chi2 = stats.chisquare(obs[1:].to_numpy(), exp[1:] / exp[1:].sum() * obs[1:].sum())
put("binom_chi2_p", chi2.pvalue, "{:.2g}")

# runtime: per-run completion in session B by tenth of the session-A runtime
dec = pd.qcut(per.loc[a_done, "rtA"], 10, labels=False)
by_dec = (per.loc[a_done, "nB"] / 4).groupby(dec).mean()
put("rt_dec_fast", by_dec.iloc[0], pct)
put("rt_dec_slow", by_dec.iloc[-1], pct)
put("rt_dec_min", by_dec.min(), pct)
put("rt_dec_max", by_dec.max(), pct)
rho_rt = stats.spearmanr(per.loc[a_done, "rtA"], per.loc[a_done, "nB"])
put("rt_rho", rho_rt.statistic, "{:.3f}")
edges = per.loc[a_done, "rtA"].quantile(np.linspace(0, 1, 11)).to_numpy()
put("rt_slow_edge", edges[-2], "{:,.0f}")
put("rt_fast_edge", edges[1], "{:,.0f}")

# hyperparameters: points completed only in session B against points completed in both
smd = {}
for n in HP:
    x = per[n]
    if n in ["bias", "criterion", "elem_prop"]:
        for level in sorted(x.unique()):
            xi = (x == level).astype(float)
            smd[f"{n}={level}"] = (xi[b_only].mean() - xi[both].mean()) / xi.std()
    else:
        smd[n] = (x[b_only].mean() - x[both].mean()) / x.std()
smd = pd.Series(smd)
se_smd = np.sqrt(1 / b_only.sum() + 1 / both.sum())
put("smd_max", smd.abs().max(), "{:.3f}")
put("smd_max_name", tt(smd.abs().idxmax().split("=")[0]), "{}")
put("smd_se", se_smd, "{:.3f}")
put("smd_n_out", int((smd.abs() > 2 * se_smd).sum()))
put("smd_n", len(smd))
v1rt = runs1.groupby("key")["runtime"].median()
put("rt_both_median_any", v1rt[both].median(), "{:.0f}")
put("rt_bonly_median_any", v1rt[b_only].median(), "{:.0f}")

fig = plt.figure(figsize=(W_SI, 4.2), layout="constrained")
gs_ = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
axs = [fig.add_subplot(gs_[0, 0]), fig.add_subplot(gs_[1, 0]), fig.add_subplot(gs_[:, 1])]
ax = axs[0]
ax.bar(np.arange(5) - 0.2, obs, width=0.4, color=C[0], label="observed")
ax.bar(np.arange(5) + 0.2, exp, width=0.4, color="white", edgecolor=C[1], lw=1.2, label="binomial")
ax.set_xlabel("completed B runs")
ax.set_ylabel("points completed in session A")
ax.legend()
ax.set_title("(a)", loc="left")
ax = axs[1]
ax.plot(np.arange(1, 11), 100 * by_dec.to_numpy(), "o-", color=C[0], ms=4)
ax.axhline(100 * pb, color=GREY, ls="--", lw=1)
ax.set_ylim(70, 90)
ax.set_xticks(range(1, 11))
ax.set_xlabel("tenth of A runtime (1 = fastest)")
ax.set_ylabel("B runs completed (%)")
ax.set_title("(b)", loc="left")
ax = axs[2]
order = smd.sort_values()
ax.axvspan(-2 * se_smd, 2 * se_smd, color="#e6e6e6", lw=0)
ax.plot(order.to_numpy(), np.arange(len(order)), "o", color=C[0], ms=3)
ax.set_yticks(np.arange(len(order)))
ax.set_yticklabels([s.replace("_", " ") for s in order.index])
ax.set_ylim(-0.7, len(order) - 0.3)
ax.tick_params(axis="y", length=0)
ax.axvline(0, color=GREY, lw=0.8)
ax.set_xlabel("standardized difference")
ax.set_title("(c)", loc="left")
fig.savefig(SI / "fig_run_record.pdf")
plt.close(fig)

# %% S-2: version 2 campaign
runs = v2
put("v2_runs", len(runs))
put("v2_sets", len(sets))
put("v2_a100", int((runs["gpu"] == A100).sum()))
put("v2_other", int((runs["gpu"] != A100).sum()))
gpu_counts = runs["gpu"].value_counts()
put("v2_l40s", int(gpu_counts.get("NVIDIA L40S", 0)))
put("v2_p100", int(gpu_counts.get("Tesla P100-PCIE-16GB", 0)))
put("v2_gpu_days", runs.loc[runs["gpu"] == A100, "runtime"].sum() / 86400, "{:.1f}")
put("v1_gpu_days", runs["v1_runtime"].sum() / 86400, "{:.0f}")
put("v1_runtime_max", runs["v1_runtime"].max(), "{:,.0f}")
put("v1_runs_over_hour", int((runs["v1_runtime"] > 3600).sum()))
put("v2_runtime_max", runs["runtime"].max(), "{:,.0f}")
a100 = runs["gpu"] == A100
put("rt_ratio_a100", (runs.loc[a100, "runtime"] / runs.loc[a100, "v1_runtime"]).median(), "{:.2f}")
put("v2_seed_unique", runs["sample_seed"].nunique())
rep = v2.groupby("set_id").size()
put("rep_mean", rep.mean(), "{:.2f}")
for k in range(1, 6):
    put(f"rep_{k}", int((rep == k).sum()))
sbatch = (ROOT / "scripts/crabnet_hyperparameter/byu_rc/rerun.sbatch").read_text()
for opt in ["time", "ntasks", "mem", "qos"]:
    mt = re.search(rf"#SBATCH --{opt}[= ]([^\s]+)", sbatch)
    put(f"sbatch_{opt}", mt.group(1) if mt else "", "{}")
envsh = (ROOT / "scripts/crabnet_hyperparameter/byu_rc/setup_env.sh").read_text()
for pkg, pat in [
    ("torch", r"torch==([\w.+]+)"), ("crabnet", r"crabnet==([\w.]+)"),
    ("sklearn", r"scikit-learn==([\w.]+)"), ("matbench", r"matbench==([\w.]+)"),
    ("python", r"python[= ]?(3\.\d+)"),
]:  # fmt: skip
    mt = re.search(pat, envsh)
    put(f"env_{pkg}", mt.group(1) if mt else "??", "{}")

# %% S-4 the cross-validation error of version 1
old = git("show", "v0.2.1:src/matsci_opt_benchmarks/crabnet_hyperparameter/core.py").splitlines()
new = (ROOT / "src/matsci_opt_benchmarks/crabnet_hyperparameter/utils/parameters.py").read_text().splitlines()


def excerpt(lines, start, stop):
    i = next(k for k, s in enumerate(lines) if start in s)
    j = next(k for k in range(i, len(lines)) if stop in lines[k])
    keep = [s for s in lines[i : j + 1] if s.strip() and not s.strip().startswith("#")]
    indent = min(len(s) - len(s.lstrip()) for s in keep)
    return "\n".join(s[indent:] for s in keep) + "\n"


code_v1 = excerpt(old, "cb = CrabNet(**correct_parameterization(parameterization))", "task.record(fold, predictions)")
code_v1 = [s for s in code_v1.splitlines() if not s.startswith(("try:", "mb = "))]
code_v1 = "\n".join(code_v1[:1] + [s[4:] for s in code_v1[1:]]) + "\n"
(SI / "code_v1.txt").write_text(code_v1)
i0 = next(k for k, s in enumerate(new) if "def matbench_metric_calculator" in s)
(SI / "code_v2.txt").write_text(excerpt(new[i0:], "for task in mb.tasks:", "task.record(fold, predictions)"))
put("v1_tag", "v0.2.1", "{}")
put("fix_commit", "455babd", "{}")
put("fix_date", git("log", "-1", "--format=%ad", "--date=format:%Y-%m-%d", "455babd").strip(), "{}")

both1 = v1.loc[v2["v1_row"].to_numpy(), ["mae", "rmse", "runtime"]].to_numpy()
cmp_ = v2[["set_id", "train_frac", "mae", "rmse", "runtime", "gpu"]].copy()
cmp_[["v1_mae", "v1_rmse", "v1_runtime"]] = both1
assert np.allclose(cmp_["v1_runtime"], v2["v1_runtime"])
for o in ["mae", "rmse"]:
    put(f"cv_run_ratio_{o}", (cmp_[o] / cmp_[f"v1_{o}"]).median(), "{:.3f}")
    put(f"cv_run_up_{o}", (cmp_[o] > cmp_[f"v1_{o}"]).mean(), pct)
    put(f"cv_v1_min_{o}", cmp_[f"v1_{o}"].min(), "{:.3f}")
    put(f"cv_v1_max_{o}", cmp_[f"v1_{o}"].max(), "{:.3f}")
    put(f"cv_v2_min_{o}", cmp_[o].min(), "{:.3f}")
    put(f"cv_v2_max_{o}", cmp_[o].max(), "{:.3f}")
sm = cmp_.groupby("set_id").agg(
    tf=("train_frac", "first"), mae=("mae", "mean"), rmse=("rmse", "mean"), v1_mae=("v1_mae", "mean"), v1_rmse=("v1_rmse", "mean")
)
sm["runtime"] = cmp_[cmp_["gpu"] == A100].groupby("set_id")["runtime"].mean()
sm["v1_runtime"] = cmp_.groupby("set_id")["v1_runtime"].mean()
for o in ["mae", "rmse", "runtime"]:
    if o != "runtime":
        put(f"cv_set_ratio_{o}", (sm[o] / sm[f"v1_{o}"]).median(), "{:.3f}")
    put(f"cv_set_rho_{o}", stats.spearmanr(sm[o], sm[f"v1_{o}"], nan_policy="omit").statistic, "{:.3f}")
k5 = int(round(0.05 * len(sm)))
put("cv_k5", k5)
put("cv_k5_kept", len(set(sm["v1_mae"].nsmallest(k5).index) & set(sm["mae"].nsmallest(k5).index)))
b1 = sm["v1_mae"].idxmin()
put("cv_best_v1_v1", sm.loc[b1, "v1_mae"], "{:.3f}")
put("cv_best_v1_v2", sm.loc[b1, "mae"], "{:.3f}")
put("cv_best_v1_rank_v2", int(sm["mae"].rank(method="min")[b1]))
b2 = sm["mae"].idxmin()
put("cv_best_v2_v2", sm.loc[b2, "mae"], "{:.3f}")
put("cv_best_v2_v1", sm.loc[b2, "v1_mae"], "{:.3f}")
put("cv_best_v2_rank_v1", int(sm["v1_mae"].rank(method="min")[b2]))
BINS = [0.01, 0.1, 0.3, 0.7, 1.0000001]
sm["bin"] = pd.cut(sm["tf"], BINS, right=False)
rows = []
for b, g in sm.groupby("bin", observed=True):
    lo, hi = b.left, min(b.right, 1.0)
    rows.append(
        [
            f"{lo:g} to {hi:g}", f"{len(g):,}", f"{g['v1_mae'].median():.3f}", f"{g['mae'].median():.3f}",
            f"{(g['mae'] / g['v1_mae']).median():.3f}", f"{(g['rmse'] / g['v1_rmse']).median():.3f}",
        ]
    )  # fmt: skip
table(
    "cverror",
    "@{}lrrrrr@{}",
    ["\\texttt{train\\_frac}", "Sets", "MAE v1 (eV)", "MAE v2 (eV)", "MAE ratio", "RMSE ratio"],
    rows,
)
folds = [v2[f"fold{i}_mae"].median() for i in range(5)]
for i, f in enumerate(folds):
    put(f"fold{i}_median", f, "{:.3f}")

fig, axs = plt.subplots(1, 2, figsize=(0.9 * W_SI, 2.4), layout="constrained")
ax = axs[0]
edges = np.linspace(0.01, 1.0, 21)
mid = 0.5 * (edges[1:] + edges[:-1])
for o, c, ls in [("mae", C[0], "-"), ("rmse", C[1], "--")]:
    r = (sm[o] / sm[f"v1_{o}"]).groupby(pd.cut(sm["tf"], edges, include_lowest=True), observed=False)
    q = r.quantile([0.25, 0.5, 0.75]).unstack()
    ax.fill_between(mid, q[0.25], q[0.75], color=c, alpha=0.2, lw=0)
    ax.plot(mid, q[0.5], color=c, ls=ls, label=o.upper())
ax.axhline(1, color=GREY, lw=0.8, ls="--")
ax.set_xlabel("train\\_frac".replace("\\", ""))
ax.set_ylabel("version 2 / version 1 (set means)")
ax.legend()
ax.set_title("(a)", loc="left")
ax = axs[1]
data = [v2[f"fold{i}_mae"].to_numpy() for i in range(5)]
ax.boxplot(data, showfliers=False, widths=0.5, medianprops={"color": C[0]})
ax.set_xticks(range(1, 6))
ax.set_xticklabels([str(i) for i in range(5)])
ax.set_xlabel("Matbench fold")
ax.set_ylabel("version 2 test MAE of the fold (eV)")
ax.set_title("(b)", loc="left")
fig.savefig(SI / "fig_cverror.pdf")
plt.close(fig)

# %% S-5 repeats and noise
r3 = v2[v2["gpu"] == A100]
n_a100 = r3.groupby("set_id").size()
r3 = r3[r3["set_id"].isin(n_a100.index[n_a100 >= 3])]
put("noise_sets", r3["set_id"].nunique())
put("noise_runs", len(r3))
assert (v2.groupby("set_id")["model_size"].nunique() == 1).all()
rows = []
for o, unit_, f in [("mae", "eV", "{:.4f}"), ("rmse", "eV", "{:.4f}"), ("runtime", "s", "{:.1f}")]:
    g = r3.groupby("set_id")[o]
    sd, mean = g.std(ddof=1), g.mean()
    z = ((r3[o] - g.transform("mean")) / g.transform("std")).dropna()
    q5, q50, q95 = sd.quantile([0.05, 0.5, 0.95])
    rho = stats.spearmanr(sd, mean).statistic
    rows.append([o.upper() if o != "runtime" else "Runtime", unit_, f.format(q5), f.format(q50), f.format(q95), f"{q95 / q5:.0f}", num(rho), num(stats.skew(z))])
    for k, x in [("p5", q5), ("p50", q50), ("p95", q95)]:
        put(f"sd_{o}_{k}", x, f)
    put(f"sd_{o}_fold", q95 / q5, "{:.0f}")
    put(f"sd_{o}_rho", rho, "{:.2f}")
    put(f"sd_{o}_skew", stats.skew(z), "{:.2f}")
table(
    "spread",
    "@{}llrrrrrr@{}",
    ["Output", "Unit", "SD, 5th pct.", "median", "95th pct.", "95th/5th", "$\\rho$(SD, mean)", "Skewness"],
    rows,
)
na = json.loads((REV / "analysis/noise_ablation_summary.json").read_text())
put("abl_train_sets", na["design"]["n_train_groups"])
put("abl_test_sets", na["design"]["n_test_groups"])
put("abl_test_runs", na["design"]["n_test_runs"])
LABEL = {"m1": "M1 rank-conditioned", "m1_support": "M1 ranks on [0.2, 1]", "m1_recentered": "M1 recentered",
         "m2": "M2 constant Gaussian", "m3": "M3 heterosk.\\ Gaussian"}  # fmt: skip
# the same comparison with the split over the 400 k-means clusters of heldout_by_cluster.py
nc = json.loads((REV / "analysis/noise_ablation_cluster_summary.json").read_text())
put("ablc_train_sets", nc["design"]["n_train_groups"])
put("ablc_test_sets", nc["design"]["n_test_groups"])
put("ablc_test_runs", nc["design"]["n_test_runs"])
rows = []
for split, res_ in [("Split by set", na), ("Split by cluster", nc)]:
    rows.append([f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{split}}}}}"])
    for m_, lab in LABEL.items():
        row = [lab]
        for o, f in [("mae", "{:.4f}"), ("runtime", "{:.2f}")]:
            s_ = res_[o]["scores"][m_]
            row += [f.format(s_["crps_mean"]), pct(s_["coverage80"], 0), pct(s_["coverage90"], 0)]
        rows.append(row)
table(
    "noisemodels",
    "@{}lrrrrrr@{}",
    ["Model", "MAE CRPS (eV)", "80\\%", "90\\%", "Runtime CRPS (s)", "80\\%", "90\\%"],
    rows,
)
for pre, res_ in [("abl", na), ("ablc", nc)]:
    for o in ["mae", "runtime"]:
        for dk in ["crps_diff_m1_minus_m2", "crps_diff_m1_minus_m3", "crps_diff_m3_minus_m2"]:
            d_ = res_[o]["scores"][dk]
            f = "{:.4f}" if o == "mae" else "{:.2f}"
            put(f"{pre}_{o}_{dk[10:]}", d_["mean"], f)
            put(f"{pre}_{o}_{dk[10:]}_lo", d_["ci95"][0], f)
            put(f"{pre}_{o}_{dk[10:]}_hi", d_["ci95"][1], f)
        put(f"{pre}_{o}_m3_rho", res_[o]["heteroskedasticity"]["m3_test_spearman_pred_vs_obs_group_sd"], "{:.2f}")
        put(f"{pre}_{o}_pooled_sd", res_[o]["scores"]["pooled_sd"], "{:.4f}" if o == "mae" else "{:.1f}")
        for m_ in ["m1", "m2", "m3"]:
            s_ = res_[o]["scores"][m_]
            put(f"{pre}_{o}_{m_}_crps", s_["crps_mean"], "{:.4f}" if o == "mae" else "{:.2f}")
            put(f"{pre}_{o}_{m_}_cov80", s_["coverage80"], lambda x: f"{100 * x:.0f}\\%")
        put(f"{pre}_{o}_mean_rmse", res_[o]["scores"]["mean_model_rmse_vs_test_group_means"], "{:.4f}" if o == "mae" else "{:.1f}")

# %% S-6 paired runs at three fidelities
PF = REV / "paired_fidelity"
every = pd.read_csv(PF / "paired_runs_all.csv.gz")
ok_ = every[every["error"].isna() & every["mae"].notna()]
a1 = ok_[ok_["source"] == "a100"].sort_values("finished").drop_duplicates("run_id")
put("pf_a100_runs", len(a1))
put("pf_results", len(every))
put("pf_failed", int(every["error"].notna().sum()))
put("pf_cpu_results", int((every["source"] == "cpu").sum()))
FID = ["1/9", "1/3", "1"]
fi = np.abs(np.log(a1["train_frac"].to_numpy())[:, None] - np.log([1 / 9, 1 / 3, 1])).argmin(axis=1)
pf_sets = every.drop_duplicates("set_id").set_index("set_id").sort_index()
measured = json.loads((PF / "measured.json").read_text())
GROUPS = {"random": ["random"], "good": ["good_rf", "good_hgbr"]}
rng = np.random.default_rng(0)
rows = []
pf = {}
for o in ["mae", "rmse", "runtime"]:
    Vp = np.full((pf_sets.index.max() + 1, 3, 3), np.nan)
    Vp[a1["set_id"].to_numpy(), a1["repeat"].to_numpy(), fi] = a1[o].to_numpy()
    npf = np.isfinite(Vp).sum(axis=1)
    Mp = np.nanmean(Vp, axis=1)
    for gname, members in GROUPS.items():
        idx = np.array([s for s in pf_sets.index[pf_sets["group"].isin(members)] if (npf[s] > 0).all()], dtype=int)
        for i, f in [(0, "1/9"), (1, "1/3")]:
            def sp(a, b):
                return stats.spearmanr(a, b).statistic
            rho = sp(Mp[idx, i], Mp[idx, 2])
            r2 = stats.pearsonr(Mp[idx, i], Mp[idx, 2]).statistic ** 2
            boot = []
            for _ in range(2000):
                b = rng.choice(idx, len(idx))
                boot.append((sp(Mp[b, i], Mp[b, 2]), stats.pearsonr(Mp[b, i], Mp[b, 2]).statistic ** 2))
            boot = np.array(boot)
            ret = [np.nanmean([sp(Vp[idx, a, j], Vp[idx, b_, j]) for a, b_ in [(0, 1), (0, 2), (1, 2)]]) for j in (i, 2)]
            ks_ = [npf[idx, i].mean(), npf[idx, 2].mean()]
            rel = [k * r / (1 + (k - 1) * r) for k, r in zip(ks_, ret)]
            ceiling = np.sqrt(rel[0] * rel[1])
            single = np.nanmean([sp(Vp[idx, r, i], Mp[idx, 2]) for r in range(3)])
            k10 = int(round(0.1 * len(idx)))
            best_full = set(np.argsort(Mp[idx, 2], kind="stable")[:k10])
            kept = len(best_full & set(np.argsort(Mp[idx, i], kind="stable")[:k10])) / k10
            lo, hi = np.percentile(boot[:, 0], [2.5, 97.5])
            rlo, rhi = np.percentile(boot[:, 1], [2.5, 97.5])
            pf[(o, gname, f)] = dict(rho=rho, lo=lo, hi=hi, r2=r2, rlo=rlo, rhi=rhi, ceiling=ceiling, single=single, kept=kept, n=len(idx))
            rows.append(
                [
                    {"mae": "MAE", "rmse": "RMSE", "runtime": "Runtime"}[o] if (gname, f) == ("random", "1/9") else "",
                    gname if f == "1/9" else "", f"{f}", f"{rho:.2f} [{lo:.2f}, {hi:.2f}]", f"{single:.2f}",
                    f"{ceiling:.3f}", f"{r2:.2f} [{rlo:.2f}, {rhi:.2f}]", pct(kept, 0),
                ]
            )  # fmt: skip
            for k_, x in pf[(o, gname, f)].items():
                put(f"pf_{o}_{gname}_{f.replace('/', '')}_{k_}", x, "{:.2f}" if k_ not in ["ceiling", "n"] else ("{:.3f}" if k_ == "ceiling" else "{:,}"))
    rows.append("\\midrule" if o != "runtime" else "")
rows = [r for r in rows if r != ""]
table(
    "paired",
    "@{}lllrrrrr@{}",
    ["Output", "Sets", "Fid.", "$\\rho$ of set means [95\\% CI]", "One run", "Ceiling", "$R^2$ [95\\% CI]", "Best 10\\%"],
    rows,
)
# the MAE rows must match measured.json, which the main text quotes
for gname in GROUPS:
    for f in ["1/9", "1/3"]:
        assert abs(pf[("mae", gname, f)]["rho"] - measured["groups"][gname][f]["spearman"]["value"]) < 1e-9
        assert abs(pf[("mae", gname, f)]["ceiling"] - measured["groups"][gname][f]["noise_ceiling"]["value"]) < 1e-9
for gname in ["good_rf", "good_hgbr"]:
    put(f"pf_mae_{gname}_19_rho", measured["groups"][gname]["1/9"]["spearman"]["value"], "{:.2f}")
    put(f"pf_mae_{gname}_n", measured["groups"][gname]["n_sets"])
# cost on the A100, per set and repeat
cost = a1.assign(fid=np.array(FID)[fi]).pivot_table(index=["group", "set_id", "repeat"], columns="fid", values="runtime")
cost = cost.reindex(columns=FID).dropna()
rows = []
for gname, members in GROUPS.items():
    g = cost[cost.index.get_level_values("group").isin(members)]
    row = [gname, f"{len(g):,}"]
    for f in ["1/9", "1/3"]:
        r = g[f] / g["1"]
        q1, q2, q3 = r.quantile([0.25, 0.5, 0.75])
        row += [f"{q2:.3f} [{q1:.3f}, {q3:.3f}]"]
        put(f"pf_cost_{gname}_{f.replace('/', '')}", q2, "{:.2f}")
    row += [f"{g['1'].median():.0f}"]
    put(f"pf_fullrt_{gname}", g["1"].median(), "{:.0f}")
    rows.append(row)
table("paircost", "@{}lrrrr@{}", ["Sets", "Pairs", "1/9 over 1 [IQR]", "1/3 over 1 [IQR]", "Median runtime at 1 (s)"], rows)
# CPU against A100
for o in ["mae", "rmse"]:
    bo = ok_.pivot_table(index="run_id", columns="source", values=o, aggfunc="first").reindex(columns=["a100", "cpu"]).dropna()
    d_ = bo["cpu"] - bo["a100"]
    Vp = np.full((pf_sets.index.max() + 1, 3, 3), np.nan)
    Vp[a1["set_id"].to_numpy(), a1["repeat"].to_numpy(), fi] = a1[o].to_numpy()
    rep_ = np.diff(Vp[:, :2, :], axis=1).ravel()
    rep_ = rep_[np.isfinite(rep_)]
    put(f"cpu_{o}_n", len(d_))
    put(f"cpu_{o}_mean", d_.mean(), "{:.4f}")
    put(f"cpu_{o}_se", d_.std(ddof=1) / np.sqrt(len(d_)), "{:.4f}")
    put(f"cpu_{o}_sd", d_.std(ddof=1), "{:.3f}")
    put(f"cpu_{o}_rep_sd", np.std(rep_, ddof=1), "{:.3f}")
    put(f"cpu_{o}_rho", stats.spearmanr(bo["cpu"], bo["a100"]).statistic, "{:.3f}")

# %% S-7 surrogates
import joblib  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402

mono = joblib.load(deposited("v3", "surrogate_models_hgbr_mono.pkl"))
rows = []
for o in ["mae", "rmse", "runtime", "model_size"]:
    m_ = mono[o]
    inner = m_.regressor_ if hasattr(m_, "regressor_") else m_
    pr = inner.get_params()
    cst = pr["monotonic_cst"] or {}
    rows.append(
        [
            tt(o), f"{pr['learning_rate']:.4f}", pr["max_iter"], pr["max_leaf_nodes"] or "none", pr["min_samples_leaf"],
            ", ".join(f"{tt(k)} {'+' if v > 0 else '$-$'}" for k, v in cst.items()) or "none",
            "log" if hasattr(m_, "regressor") else "none", inner.n_features_in_,
        ]
    )  # fmt: skip
table(
    "surrsettings",
    "@{}lrrrrlcr@{}",
    ["Output", "Learn.\\ rate", "Iter.", "Max.\\ leaves", "Min.\\ leaf", "Monotone in", "Target", "Inputs"],
    rows,
)
put("mono_random_state", mono["mae"].get_params()["random_state"])

cv = pd.read_parquet(DATA / "cv_heldout.parquet")
assert (cv["run_id"].to_numpy() == v2["run_id"].to_numpy()).all()
sel = json.loads((REV / "paired_fidelity/selection_result.json").read_text())
put("sel_sets", sum(sel["n_sets_complete"].values()))
comp = json.loads((REV / "paired_fidelity/surrogate_comparison.json").read_text())
comp4252 = json.loads((REV / "paired_fidelity/surrogate_comparison_4252.json").read_text())
acc = pd.read_csv(REV / "analysis/surrogate_heldout_accuracy.csv")
acc = acc[acc["data"] == "v2"].set_index(["method", "output"])
set_mean_mae = v2.groupby("set_id")["mae"].mean()
best_sets = set_mean_mae.index[set_mean_mae <= set_mean_mae.quantile(0.1)]
rows = []
held = {}
UNITS = {"mae": "eV", "rmse": "eV", "runtime": "s", "model_size": "parameters"}
for name, o in [("mae", "mae"), ("rmse", "rmse"), ("runtime", "runtime"), ("runtime_seconds", "runtime"), ("model_size", "model_size")]:
    rowsel = cv[f"fold_{name}"] >= 0
    y = v2.loc[rowsel, o].to_numpy()
    pred = cv.loc[rowsel, f"pred_{name}"].to_numpy().astype(float)
    fold = cv.loc[rowsel, f"fold_{name}"].to_numpy()
    base = np.empty_like(y)
    for i in range(5):
        base[fold == i] = y[fold != i].mean()
    h = {
        "mae": mean_absolute_error(y, pred), "rmse": np.sqrt(mean_squared_error(y, pred)), "r2": r2_score(y, pred),
        "base_mae": mean_absolute_error(y, base), "base_r2": r2_score(y, base), "n": len(y),
    }  # fmt: skip
    if o == "mae":
        inb = v2.loc[rowsel, "set_id"].isin(best_sets).to_numpy()
        h["best10"] = mean_absolute_error(y[inb], pred[inb])
    held[name] = h
    f = {"eV": "{:.4f}", "s": "{:.1f}", "parameters": "{:,.0f}"}[UNITS[o]]
    for k in ["mae", "rmse", "base_mae"]:
        put(f"cv_{name}_{k}", h[k], f)
    put(f"cv_{name}_r2", h["r2"], "{:.3f}")
    put(f"cv_{name}_base_r2", h["base_r2"], "{:.4f}")
    put(f"cv_{name}_n", h["n"])
    if name == "runtime_seconds":
        continue
    label = {"mae": "MAE (eV)", "rmse": "RMSE (eV)", "runtime": "Runtime (s)", "model_size": "Model size (parameters)"}[o]
    r_rf, r_hg = acc.loc[("rf", o)], acc.loc[("hgbr", o)]
    rows.append(
        [
            label, f.format(h["base_mae"]), f.format(r_rf["mae"]), f.format(r_hg["mae"]), f.format(h["mae"]),
            f"{r_rf['r2']:.3f}", f"{r_hg['r2']:.3f}", f"{h['r2']:.3f}",
        ]
    )  # fmt: skip
table(
    "heldout",
    "@{}lrrrrrrr@{}",
    ["Output", "Mean", "RF", "GB", "Monotone", "$R^2$ RF", "$R^2$ GB", "$R^2$ mono."],
    rows,
)
put("cv_mae_best10", held["mae"]["best10"], "{:.4f}")
assert abs(held["mae"]["mae"] - sel["criteria"]["hgbr_mono"]["1_heldout_all"]) < 5e-4
put("sel_crit1_mono", sel["criteria"]["hgbr_mono"]["1_heldout_all"], "{:.4f}")
put("sel_crit2_mono", sel["criteria"]["hgbr_mono"]["2_heldout_best10pct"], "{:.4f}")

# the runtime model fit on seconds, on all A100 runs, at the deposited sets
sec_path = DATA / "runtime_seconds_at_sets.parquet"
Xs = sets.reset_index().copy()
Xs["bias"] = Xs["bias"].astype(int)
Xs["use_RobustL1"] = (Xs["criterion"] == "RobustL1").astype(int)
for prop in ["magpie", "mat2vec", "onehot"]:
    Xs[f"elem_prop_{prop}"] = (Xs["elem_prop"] == prop).astype(int)
Xs["runtime_rank"] = 0.5
cols_rt = FEATURES + ["runtime_rank"]
if not sec_path.exists():
    tr = v2[v2["gpu"] == A100].copy()
    tr["bias"] = tr["bias"].astype(int)
    tr["use_RobustL1"] = (tr["criterion"] == "RobustL1").astype(int)
    for prop in ["magpie", "mat2vec", "onehot"]:
        tr[f"elem_prop_{prop}"] = (tr["elem_prop"] == prop).astype(int)
    msec = clone(mono["runtime"].regressor).fit(tr[cols_rt], tr["runtime"])
    out = {}
    for f_, tf in [("19", 1 / 9), ("1", 1.0)]:
        out[f"pred_{f_}"] = msec.predict(Xs[cols_rt].assign(train_frac=tf))
    pd.DataFrame(out).to_parquet(sec_path, index=False)
secp = pd.read_parquet(sec_path)
rt_min = v2.loc[v2["gpu"] == A100, "runtime"].min()
put("rt_min_measured", rt_min, "{:.1f}")
put("sec_below_min_share", (secp["pred_19"] < rt_min).mean(), lambda x: f"{100 * x:.0f}\\%")
put("sec_min_19", secp["pred_19"].min(), "{:.0f}")
put("sec_negative_share", (secp["pred_19"] < 0).mean(), lambda x: f"{100 * x:.1f}\\%")
logp = {f_: mono["runtime"].predict(Xs[cols_rt].assign(train_frac=tf)) for f_, tf in [("19", 1 / 9), ("1", 1.0)]}
put("log_min_19", logp["19"].min(), "{:.1f}")
put("log_min_1", logp["1"].min(), "{:.1f}")
put("crit6_sel_mono", sel["criteria"]["hgbr_mono"]["6_runtime_log10"], "{:.3f}")
put("crit6_4252_mono", comp4252["criteria"]["hgbr_mono"]["6_runtime_log10"], "{:.3f}")
put("crit6_4252_hgbr", comp4252["criteria"]["hgbr"]["6_runtime_log10"], "{:.3f}")
put("crit6_4252_rf", comp4252["criteria"]["rf"]["6_runtime_log10"], "{:.3f}")
for k_ in ["rf", "hgbr", "hgbr_mono"]:
    put(f"ranksum_sel_{k_}", sel["rank_sum"][k_], "{:.0f}")
    put(f"ranksum_all_{k_}", comp["rank_sum"][k_], "{:.0f}")
    put(f"ranksum_4252_{k_}", comp4252["rank_sum"][k_], "{:.0f}")
nz = comp["details"]["hgbr_mono"]["noise"]
for g_ in ["random", "good"]:
    for f_ in ["1/9", "1/3", "1"]:
        r_ = nz[f"{g_} {f_}"]["surrogate_eV"] / nz[f"{g_} {f_}"]["measured_eV"]
        put(f"noise_ratio_{g_}_{f_.replace('/', '')}", r_, "{:.1f}")
# the seven criteria on the three scorings
CRIT = [
    ("1_heldout_all", "1. Held-out MAE error, all runs (eV)", "{:.4f}"),
    ("2_heldout_best10pct", "2. Held-out MAE error, best 10\\% of sets (eV)", "{:.4f}"),
    ("3_paired_values_random", "3. MAE error, paired random sets (eV)", "{:.4f}"),
    ("4_paired_values_good_not_own", "4. MAE error, good sets picked by the other (eV)", "{:.4f}"),
    ("5_rankings_across_fidelities", "5. Ranking across fidelities", "{:.3f}"),
    ("6_runtime_log10", "6. Runtime ($\\log_{10}$ s)", "{:.3f}"),
    ("7_noise_log_ratio", "7. Noise (log ratio)", "{:.3f}"),
]
rows = []
for key, lab, f in CRIT:
    row = [lab]
    for res in [sel, comp]:
        row += [f.format(res["criteria"][m__][key]) for m__ in ["rf", "hgbr", "hgbr_mono"]]
    rows.append(row)
rows.append("\\midrule")
rows.append(["Rank sum"] + [f"{res['rank_sum'][m__]:.0f}" for res in [sel, comp] for m__ in ["rf", "hgbr", "hgbr_mono"]])
table(
    "criteria",
    "@{}lrrrrrr@{}",
    ["", "\\multicolumn{3}{c}{" + f"{sum(sel['n_sets_complete'].values())}" + " sets, rule}", "\\multicolumn{3}{c}{4,500 A100 runs}"],
    [["Criterion", "RF", "GB", "Mono.", "RF", "GB", "Mono."]] + rows,
)

# a later check: held-out error with near neighbors kept out of training (heldout_by_cluster.py)
hc = json.loads((REV / "analysis/heldout_cluster/summary.json").read_text())
METHODS = ["rf", "hgbr", "hgbr_mono"]
put("hc_clusters", hc["n_clusters"])
for q_, k_ in [("0.1", "p10"), ("0.5", "median"), ("0.9", "p90")]:
    put(f"hc_size_{k_}", hc["cluster_size"][q_], "{:.0f}")
    for split in ["set", "cluster", "deposited", "paired_random"]:
        v_ = hc["nn"][split][q_]
        put(f"hc_nn_{split}_{k_}", v_, "{:.3f}" if split == "deposited" or v_ < 0.1 else "{:.2f}")
rows = []
for o in ["mae", "rmse", "runtime", "model_size"]:
    f = {"eV": "{:.4f}", "s": "{:.1f}", "parameters": "{:,.0f}"}[UNITS[o]]
    label = {"mae": "MAE (eV)", "rmse": "RMSE (eV)", "runtime": "Runtime (s)", "model_size": "Model size"}[o]
    row = [label]
    for scheme in ["set", "cluster", "paired"]:
        row += [f.format(hc[scheme][f"{m}_{o}"]["mae"]) for m in METHODS]
    rows.append(row)
    for m in METHODS:
        for scheme in ["set", "cluster", "paired"]:
            put(f"hc_{scheme}_{m}_{o}", hc[scheme][f"{m}_{o}"]["mae"], f)
            put(f"hc_{scheme}_{m}_{o}_r2", hc[scheme][f"{m}_{o}"]["r2"], "{:.2f}")
        if o != "model_size":
            put(f"hc_paired_{m}_{o}_setmean", hc["paired"][f"{m}_{o}"]["set_mean_mae"], f)
        for fid in ["1/9", "1/3", "1"]:
            put(f"hc_paired_{m}_{o}_{fid.replace('/', '')}", hc["paired"][f"{m}_{o}"][f"mae_{fid}"], f)
    for m in METHODS:
        put(f"hc_ratio_{m}_{o}", hc["cluster"][f"{m}_{o}"]["mae"] / hc["set"][f"{m}_{o}"]["mae"], "{:.1f}")
for m in METHODS:
    put(f"hc_cluster_{m}_best10", hc["cluster"][f"{m}_mae"]["mae_best10"], "{:.4f}")
    put(f"hc_set_{m}_best10", hc["set"][f"{m}_mae"]["mae_best10"], "{:.4f}")
table(
    "heldoutcluster",
    "@{}lrrrrrrrrr@{}",
    ["", "\\multicolumn{3}{c}{Grouped by set}", "\\multicolumn{3}{c}{Grouped by cluster}", "\\multicolumn{3}{c}{Paired random sets}"],
    rows,
    sub=["Output"] + ["RF", "GB", "Mono."] * 3,
)
put("hc_paired_nn_median", hc["paired_points"]["nn_median"], "{:.2f}")
put("hc_paired_n", hc["paired"]["hgbr_mono_mae"]["n"])
# error of the monotone model against the distance from a held-out set to the nearest training set
rows = []
ebd = pd.DataFrame(hc["error_by_distance"], columns=["method", "split", "lo", "hi", "d_median", "mae", "n"])
ebd = ebd[ebd["method"] == "hgbr_mono"]
for (lo, hi), g in ebd.groupby(["lo", "hi"], sort=True):
    row = [f"{lo:g} to {hi:g}"]
    for split in ["set", "cluster"]:
        r_ = g[g["split"] == split]
        row += [f"{int(r_['n'].iloc[0]):,}", f"{r_['mae'].iloc[0]:.4f}"] if len(r_) else ["", ""]
    rows.append(row)
table("heldoutdistance", "@{}lrrrr@{}", ["Distance", "Runs, by set", "Error", "Runs, by cluster", "Error"], rows)
# the buffer check (MAE only, 1,000 held-out sets, three seeds)
if "buffer" in hc:
    bf = pd.DataFrame(hc["buffer"])
    rows = []
    for (kind, r_), g in bf.groupby(["kind", "radius"], sort=True):
        if kind == "random" and r_ == 0:
            continue
        lab = "none removed" if r_ == 0 else (f"within {r_:g} removed" if kind == "buffer" else f"as many at random ({r_:g})")
        g = g.set_index("method")
        row = [lab, f"{g['n_train_sets'].mean():,.0f}", f"{g['nn_median'].mean():.2f}"]
        row += [f"{g.loc[m, 'mae']:.4f}" if m in g.index else "" for m in METHODS]
        rng = ["", "", ""] + [f"\\scriptsize({g.loc[m, 'mae_min']:.4f}-{g.loc[m, 'mae_max']:.4f})" if m in g.index else "" for m in METHODS]
        rows += ([] if not rows else ["\\addlinespace[2pt]"]) + [row, rng]
        for m in METHODS:
            if m in g.index:
                put(f"hb_{kind}_{str(r_).replace('.', '')}_{m}", g.loc[m, "mae"], "{:.4f}")
        put(f"hb_{kind}_{str(r_).replace('.', '')}_sets", g["n_train_sets"].mean(), "{:,.0f}")
        put(f"hb_{kind}_{str(r_).replace('.', '')}_nn", g["nn_median"].mean(), "{:.2f}")
    table("heldoutbuffer", "@{}lrrrrr@{}", ["Training sets", "Number", "Distance", "RF", "GB", "Mono."], rows)
# the rule with criteria 1 and 2 from the cluster split
rows = []
for name, lab in [("as_applied", "As applied"), ("refit", "Runtime refit"), ("all_a100", "All A100 runs")]:
    c_ = hc["selection_check"][name]
    rows.append([lab] + [f"{c_['set']['rank_sum'][m]:.0f}" for m in METHODS] + [f"{c_['cluster']['rank_sum'][m]:.0f}" for m in METHODS])
    for m in METHODS:
        put(f"hs_{name}_{m}", c_["cluster"]["rank_sum"][m], "{:.0f}")
        for ci in ["1_heldout_all", "2_heldout_best10pct"]:
            put(f"hs_{name}_{m}_rank{ci[0]}", c_["cluster"]["ranks_1_2"][m][ci], "{:.0f}")
table(
    "selectioncheck",
    "@{}lrrrrrr@{}",
    ["", "\\multicolumn{3}{c}{By set}", "\\multicolumn{3}{c}{By cluster}"],
    rows,
    sub=["Scoring", "RF", "GB", "Mono.", "RF", "GB", "Mono."],
)
# tuned against default gradient boosting settings, with and without the monotone constraints
SETTINGS = [("hgbr", "Tuned"), ("hgbr_mono", "Tuned, monotone"), ("hgbr_def", "Default"), ("hgbr_def_mono", "Default, monotone")]
rows = []
for scheme, lab in [("set", "Grouped by set"), ("cluster", "Grouped by cluster"), ("paired", "Paired random sets")]:
    rows += ([] if not rows else ["\\addlinespace[2pt]"]) + [f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{lab}}}}} \\\\"]
    for m, name in SETTINGS:
        row = [name]
        for o in ["mae", "rmse", "runtime", "model_size"]:
            f = {"eV": "{:.4f}", "s": "{:.1f}", "parameters": "{:,.0f}"}[UNITS[o]]
            row.append(f.format(hc[scheme][f"{m}_{o}"]["mae"]))
            put(f"hd_{scheme}_{m}_{o}", hc[scheme][f"{m}_{o}"]["mae"], f)
        rows.append(row)
    for m, _ in SETTINGS:
        if scheme != "paired":
            put(f"hd_{scheme}_{m}_best10", hc[scheme][f"{m}_mae"]["mae_best10"], "{:.4f}")
put("hd_gain_pct", 100 * (1 - hc["cluster"]["hgbr_def_mae"]["mae"] / hc["cluster"]["hgbr_mono_mae"]["mae"]), "{:.0f}")
table("heldoutsettings", "@{}lrrrr@{}", ["Settings", "MAE (eV)", "RMSE (eV)", "Runtime (s)", "Model size"], rows)
# the ten candidates of the search, and the default settings, scored by cluster (MAE)
srch = pd.DataFrame(hc["search"]["mae"]).sort_values("candidate")
acc_ = pd.read_csv(REV / "analysis/surrogate_heldout_accuracy.csv").query("method == 'hgbr' and output == 'mae' and data == 'v2'").iloc[0]
picked = json.loads(acc_["params"])
rows = []
for _, r_ in srch.iterrows():
    leaves = "none" if pd.isna(r_["max_leaf_nodes"]) else f"{r_['max_leaf_nodes']:.0f}"
    tag = "default" if r_["source"] == "default" else f"{r_['candidate'] + 1:.0f}"
    if r_["source"] == "search" and np.isclose(r_["learning_rate"], picked["learning_rate"]) and r_["max_iter"] == picked["max_iter"]:
        tag += " (chosen)"
        put("hd_search_chosen_mae", r_["mae"], "{:.4f}")
    rows.append([tag, f"{r_['learning_rate']:.3f}", f"{r_['max_iter']:.0f}", leaves, f"{r_['mae']:.4f}", f"{np.sqrt(r_['mse']):.4f}"])
best_ = srch.loc[srch["mae"].idxmin()]
put("hd_search_best_mae", best_["mae"], "{:.4f}")
put("hd_search_best_leaves", "none" if pd.isna(best_["max_leaf_nodes"]) else f"{best_['max_leaf_nodes']:.0f}", "{}")
cand_ = srch[srch["source"] == "search"]
put("hd_search_best_cand_mae", cand_["mae"].min(), "{:.4f}")
put("hd_search_nolimit_lo", cand_.loc[cand_["max_leaf_nodes"].isna(), "mae"].min(), "{:.4f}")
put("hd_search_nolimit_hi", cand_.loc[cand_["max_leaf_nodes"].isna(), "mae"].max(), "{:.4f}")
put("hd_search_limit_lo", cand_.loc[cand_["max_leaf_nodes"].notna(), "mae"].min(), "{:.4f}")
put("hd_search_limit_hi", cand_.loc[cand_["max_leaf_nodes"].notna(), "mae"].max(), "{:.4f}")
table("searchcluster", "@{}lrrrrr@{}", ["Candidate", "Learning rate", "Iterations", "Leaves", "MAE error (eV)", "RMSE (eV)"], rows)
# the selection rule with the two default-settings models added (all 4,500 A100 runs)
wd = hc["selection_check"]["all_a100_with_defaults"]
for variant in ["set", "cluster"]:
    for m in ["rf", "hgbr", "hgbr_mono", "hgbr_def", "hgbr_def_mono"]:
        put(f"hd_rule_{variant}_{m}", wd[variant]["rank_sum"][m], "{:.0f}")


def md_to_latex(text):
    out, items, para = [], [], []

    def inline(s):
        s = s.replace("%", "\\%").replace("&", "\\&")
        parts = s.split("`")
        return "".join(p.replace("_", "\\_") if i % 2 == 0 else tt(p) for i, p in enumerate(parts))

    def flush():
        if para:
            out.append(inline(" ".join(para)) + "\n")
            para.clear()

    lines = text.splitlines()
    k = 0
    while k < len(lines):
        s = lines[k]
        if s.startswith("# "):
            k += 1
            continue
        if s.startswith("## "):
            flush()
            out.append(f"\\paragraph{{{inline(s[3:])}}}")
        elif s.startswith("|"):
            flush()
            rows_ = []
            while k < len(lines) and lines[k].startswith("|"):
                cells = [c.strip() for c in lines[k].strip("|").split("|")]
                if not set("".join(cells)) <= set("-: "):
                    rows_.append(cells)
                k += 1
            out.append("\\begin{tabular}{@{}l>{\\raggedright\\arraybackslash}p{0.75\\linewidth}@{}}\\toprule")
            out.append(" & ".join(f"\\textbf{{{inline(c)}}}" for c in rows_[0]) + " \\\\\\midrule")
            out += [" & ".join(inline(c) for c in r) + " \\\\" for r in rows_[1:]]
            out.append("\\bottomrule\\end{tabular}\n")
            continue
        elif re.match(r"\d+\. ", s):
            flush()
            item = [s.split(". ", 1)[1]]
            k += 1
            while k < len(lines) and lines[k].startswith("   "):
                item.append(lines[k].strip())
                k += 1
            items.append(inline(" ".join(item)))
            if k >= len(lines) or not re.match(r"\d+\. ", lines[k]):
                out.append("\\begin{enumerate}\n" + "\n".join(f"\\item {i}" for i in items) + "\n\\end{enumerate}")
                items.clear()
            continue
        elif not s.strip():
            flush()
        else:
            para.append(s.strip())
        k += 1
    flush()
    return "\n".join(out) + "\n"


(SI / "selection_rule.tex").write_text(md_to_latex((REV / "paired_fidelity/selection_rule.md").read_text()))

fig, axs = plt.subplots(1, 4, figsize=(W_SI, 2.0), layout="constrained")
for ax, (name, o, lab, logs) in zip(
    axs,
    [("mae", "mae", "MAE (eV)", False), ("rmse", "rmse", "RMSE (eV)", False), ("runtime", "runtime", "runtime (s)", True),
     ("model_size", "model_size", "model size", True)],
):  # fmt: skip
    rowsel = cv[f"fold_{name}"] >= 0
    y = v2.loc[rowsel, o].to_numpy()
    pred = cv.loc[rowsel, f"pred_{name}"].to_numpy().astype(float)
    if logs:
        y, pred = np.log10(y), np.log10(np.clip(pred, 1, None))
    lo_, hi_ = np.quantile(np.r_[y, pred], [0.0005, 0.9995])
    ax.hexbin(y, pred, gridsize=45, bins="log", cmap="Blues", mincnt=1, extent=(lo_, hi_, lo_, hi_), linewidths=0)
    ax.plot([lo_, hi_], [lo_, hi_], color=GREY, lw=0.8, ls="--")
    ax.set_xlim(lo_, hi_)
    ax.set_ylim(lo_, hi_)
    ax.set_aspect("equal")
    h = held[name]
    ax.text(0.05, 0.95, (f"log\u2081\u2080 {lab}" if logs else lab) + f"\nR\u00b2 = {h['r2']:.3f}", transform=ax.transAxes, va="top",
            fontsize=7.5, linespacing=1.2)  # fmt: skip
    if ax is axs[0]:
        ax.set_ylabel("held-out prediction")
fig.supxlabel("measured", fontsize=8)
fig.savefig(SI / "fig_parity.pdf")
plt.close(fig)

# %% S-8 optimizer comparison
readme = (REV / "optimizer_comparison/README.md").read_text()


def md_table(text, heading):
    block = text.split(heading, 1)[1].split("\n## ")[0]
    lines_ = [s for s in block.splitlines() if s.startswith("|")]
    rows_ = [[c.strip() for c in s.strip().strip("|").split("|")] for s in lines_]
    return [r for r in rows_ if not set("".join(r)) <= set("-: ")]


def md_inline(s):
    s = s.replace("%", "\\%").replace("&", "\\&").replace("<=", "$\\le$").replace(">=", "$\\ge$")
    parts = s.split("`")
    return "".join(p.replace("_", "\\_") if i % 2 == 0 else tt(p) for i, p in enumerate(parts))


strat = md_table(readme, "## Strategies, constraints and mixed spaces")
table(
    "strategies",
    "@{}>{\\raggedright\\arraybackslash}p{0.12\\linewidth}>{\\raggedright\\arraybackslash}p{0.3\\linewidth}>{\\raggedright\\arraybackslash}p{0.3\\linewidth}>{\\raggedright\\arraybackslash}p{0.2\\linewidth}@{}",
    [md_inline(c) for c in strat[0]],
    [[md_inline(c) for c in r] for r in strat[1:]],
)
ver = re.search(r"Versions: (.*?)\n\n", readme, re.S).group(1).replace("\n", " ")
put("opt_versions", md_inline(ver), "{}")
summ = json.loads((OPT / "summary.json").read_text())
put("opt_budget", summ["budget"])
put("opt_init", summ["initial_points_model_based"])
put("opt_campaigns", summ["campaigns"])
for cond in ["noisy", "none"]:
    kw = summ["kendall_w"][cond]
    put(f"kw_{cond}", kw["kendall_w"], "{:.2f}")
    put(f"kw_{cond}_lo", kw["ci"][0], "{:.2f}")
    put(f"kw_{cond}_hi", kw["ci"][1], "{:.2f}")
    put(f"kw_{cond}_wo", kw["kendall_w_without_crabnet"], "{:.2f}")
    put(f"kw_{cond}_consensus", kw["spearman_crabnet_vs_consensus_of_others"], "{:.2f}")
BENCH = ["crabnet", "particle_packing", "fullerenes", "suzuki_i", "hplc", "oer_plate_3496", "branin", "levy", "styblinski_tang"]
BNAME = {"crabnet": "CrabNet", "particle_packing": "Particle packing", "fullerenes": "\\texttt{fullerenes}",
         "suzuki_i": "\\texttt{suzuki\\_i}", "hplc": "\\texttt{hplc}", "oer_plate_3496": "\\texttt{oer\\_plate\\_3496}",
         "branin": "Branin", "levy": "Levy", "styblinski_tang": "Styblinski-Tang"}  # fmt: skip
METH = ["random", "grid", "sobol", "lhs", "ga", "ax", "ax_saasbo", "bofire"]
MNAME = {"random": "Random", "grid": "Grid", "sobol": "Sobol", "lhs": "LHS", "ga": "GA", "ax": "Ax",
         "ax_saasbo": "SAASBO", "bofire": "BoFire"}  # fmt: skip
OWN = {"crabnet": "rank", "particle_packing": "rank", "fullerenes": "bnn", "suzuki_i": "bnn", "hplc": "bnn",
       "oer_plate_3496": "bnn", "branin": "gauss", "levy": "gauss", "styblinski_tang": "gauss"}  # fmt: skip
rk = pd.read_csv(OPT / "rankings.csv")
sep = pd.read_csv(OPT / "separation.csv")
for cond in ["own", "none"]:
    rows = []
    for b in BENCH:
        nz_ = OWN[b] if cond == "own" else "none"
        g = rk[(rk["benchmark"] == b) & (rk["noise"] == nz_)].set_index("method")
        s_ = sep[(sep["benchmark"] == b) & (sep["noise"] == nz_)].iloc[0]
        cells = []
        for m__ in METH:
            r_ = g.loc[m__]
            txt = num(r_["gain_mean"], "{:.2f}" if r_["gain_mean"] > -10 else "{:.0f}")
            cells.append(f"\\textbf{{{txt}}}" if r_["rank"] == 1 else txt)
        rows.append([BNAME[b]] + cells + [f"{s_['epsilon_squared']:.2f}", f"{int(s_['pairs_different'])}"])
    table(
        f"gain_{cond}",
        "@{}lrrrrrrrrrr@{}",
        ["Benchmark"] + [MNAME[m__] for m__ in METH] + ["$\\varepsilon^2$", "Pairs"],
        rows,
    )
cr = rk[(rk["benchmark"] == "crabnet") & (rk["noise"] == "rank")].set_index("method")
for m__ in METH:
    put(f"cr_gain_{m__}", cr.loc[m__, "gain_mean"], "{:.2f}")
    put(f"cr_gain_{m__}_lo", cr.loc[m__, "gain_ci_lo"], "{:.2f}")
    put(f"cr_gain_{m__}_hi", cr.loc[m__, "gain_ci_hi"], "{:.2f}")
    put(f"cr_best_{m__}", cr.loc[m__, "final_best_mean"], "{:.3f}")
    put(f"cr_rank_{m__}", cr.loc[m__, "rank"], "{:.0f}")
    put(f"cr_rank_{m__}_lo", cr.loc[m__, "rank_ci_lo"], "{:.0f}")
    put(f"cr_rank_{m__}_hi", cr.loc[m__, "rank_ci_hi"], "{:.0f}")
    put(f"cr_p1_{m__}", cr.loc[m__, "p_rank_1"], "{:.2f}")
sa = pd.read_csv(OPT / "saasbo_check.csv")
rows = []
for _, r_ in sa.iterrows():
    rows.append(
        [
            BNAME[r_["benchmark"]], {"rank": "measured", "gauss": "Gaussian", "none": "none"}.get(r_["noise"], "own"),
            MNAME[r_["versus"]], int(r_["n_pairs"]), num(r_["gain_saasbo"]), num(r_["gain_other"]),
            f"{num(r_['difference'])} [{num(r_['ci_lo'])}, {num(r_['ci_hi'])}]",
            int(r_["saasbo_better"]), pval(r_['wilcoxon_p']),
        ]
    )  # fmt: skip
table(
    "saasbo",
    "@{}lllrrrrrr@{}",
    ["Benchmark", "Noise", "Versus", "Pairs", "SAASBO", "Other", "Difference [95\\% CI]", "Better", "$p$"],
    rows,
)
refs = pd.read_csv(OPT / "references.csv").set_index("benchmark")
rows = []
for b in BENCH:
    r_ = refs.loc[b]

    def f_(x):
        if pd.isna(x):
            return ""
        return (f"{x:.4g}" if abs(x) < 1e4 else f"{x:.0f}").replace("-", "$-$") if abs(x) > 1e-6 or x == 0 else "$<10^{-6}$"

    rows.append([BNAME[b], r_["direction"], f_(r_["reference"]), f_(r_["random_median"]), f_(r_["study_best"]), f_(r_["sobol_16384_best"]),
                 f_(r_["dataset_emulated_best"]), f_(r_["known_optimum"])])  # fmt: skip
table(
    "references",
    "@{}llrrrrrr@{}",
    ["Benchmark", "Direction", "$y^{*}$", "$R$", "Study best", "Sobol best", "At data points", "Known optimum"],
    rows,
)
put("ref_crabnet", refs.loc["crabnet", "reference"], "{:.3f}")
put("ref_crabnet_measured", refs.loc["crabnet", "dataset_measured_best"], "{:.3f}")
put("ref_crabnet_random", refs.loc["crabnet", "random_median"], "{:.3f}")
ne = pd.read_csv(OPT / "noise_effect.csv")
ne = ne[ne["benchmark"] == "crabnet"]
rows = []
for _, r_ in ne.iterrows():
    if r_["method"] in ["random", "grid", "sobol", "lhs"]:
        d_, lo_, hi_ = r_["difference_incumbent"], r_["ci_lo_incumbent"], r_["ci_hi_incumbent"]
        what = "picked"
    else:
        d_, lo_, hi_ = r_["difference"], r_["ci_lo"], r_["ci_hi"]
        what = "found"
    rows.append([f"{r_['noise']} vs {r_['baseline']}", MNAME[r_["method"]], what,
                 f"{d_:.3f} [{lo_:.3f}, {hi_:.3f}]".replace("-", "$-$"), pval(r_['wilcoxon_p' if what == 'found' else 'wilcoxon_p_incumbent'])])  # fmt: skip
table("noiseeffect", "@{}llllr@{}", ["Comparison", "Strategy", "Score", "Difference in gain [95\\% CI]", "Wilcoxon $p$"], rows)
imp = pd.read_csv(OPT / "importance.csv").sort_values("total", ascending=False)
rows = [[tt(r_["input"]), f"{r_['first_order']:.3f}", f"{r_['total']:.3f}"] for _, r_ in imp.iterrows()]
half = (len(rows) + 1) // 2
rows2 = [a + (b if b else ["", "", ""]) for a, b in zip(rows[:half], rows[half:] + [None] * (2 * half - len(rows)))]
table("importance", "@{}lrrlrr@{}", ["Input", "First order", "Total", "Input", "First order", "Total"], rows2)
put("imp_small", int((imp["total"] < 0.005).sum()))
put("imp_n", len(imp))

# %% S-9 multi-fidelity and multi-objective tests
mfmo = json.loads((OPT / "crabnet_mf_mo.json").read_text())
put("mf_B", mfmo["budget_B_s"], "{:,.0f}")
put("mf_B_h", mfmo["budget_B_gpu_hours"], "{:.2f}")
put("mf_median_rt", mfmo["median_runtime_s_train_frac_1"], "{:.1f}")
put("mo_ref_mae", mfmo["hv_reference_point"]["mae_eV"], "{:.4f}")
put("mo_ref_logrt", mfmo["hv_reference_point"]["log10_runtime_s"], "{:.4f}")
put("mo_ref_rt", 10 ** mfmo["hv_reference_point"]["log10_runtime_s"], "{:.0f}")
put("mo_front_points", mfmo["best_front_points"])
put("mo_front_from_sets", mfmo["best_front_points_from_deposited_sets"])
put("mo_front_hv", mfmo["best_front_hypervolume"], "{:.3f}")
MF = {"random": "Random", "bofire": "BoFire at 1", "screen": "Screening", "hyperband": "Hyperband",
      "tpe_hyperband": "TPE + Hyperband", "bofire_mf": "BoFire, multi-fid."}  # fmt: skip
for tag, fname in [("mf", "crabnet_mf"), ("mf3x", "crabnet_mf3x")]:
    sm_ = pd.read_csv(OPT / f"{fname}_summary.csv")
    camp = pd.read_csv(OPT / f"{fname}_campaigns.csv")
    rows = []
    for m__, lab in MF.items():
        rec = sm_[(sm_["method"] == m__) & (sm_["score"] == "recommended_mae")]
        if rec.empty:
            continue
        rec = rec.iloc[0]
        anyf = sm_[(sm_["method"] == m__) & (sm_["score"] != "recommended_mae")].iloc[0]
        c_ = camp[camp["method"] == m__]

        def ci(r_, k):
            return "" if pd.isna(r_[k]) else f"{r_[k]:.3f} [{r_[k + '_ci_lo']:.3f}, {r_[k + '_ci_hi']:.3f}]".replace("-", "$-$")

        runs_ = [f"{c_[f'evaluations_train_frac_{f}'].mean():.1f}" for f in ["1", "1_3", "1_9"]]
        assert len(c_) == 20
        rows.append([lab, f"{rec['mean']:.3f}", ci(rec, "minus_random"), f"{anyf['mean']:.3f}", ci(anyf, "minus_random"), *runs_])
        put(f"{tag}_{m__}_mean", rec["mean"], "{:.3f}")
    table(
        tag,
        "@{}lrrrrrrr@{}",
        ["Strategy", "Recomm.", "Minus random [95\\% CI]", "Best run", "Minus random [95\\% CI]", "At 1", "1/3", "1/9"],
        rows,
    )
    put(f"{tag}_scores", ", ".join(sorted(sm_["score"].unique())), "{}")
camp = pd.read_csv(OPT / "crabnet_mf_campaigns.csv")
fail = camp[camp["failed_after"].notna()].sort_values("seed")
rows = [[int(r_["seed"]), int(r_["evaluations"]), pct(r_["total_cost_s"] / mfmo["budget_B_s"], 0), f"{r_['recommended_mae']:.3f}",
         md_inline(str(r_["error"]).split(":")[0])] for _, r_ in fail.iterrows()]  # fmt: skip
table("mffail", "@{}rrrrl@{}", ["Seed", "Evaluations", "Budget spent", "Recommended MAE (eV)", "Error"], rows)
put("mf_failed_n", len(fail))
bmf = camp[camp["method"] == "bofire_mf"]
put("bmf_share_19", bmf["evaluations_train_frac_1_9"].sum() / bmf["evaluations"].sum(), lambda x: f"{100 * x:.0f}\\%")
put("bmf_runs_1", bmf["evaluations_train_frac_1"].mean(), "{:.1f}")
mo_s = pd.read_csv(OPT / "crabnet_mo_summary.csv")
mo_c = pd.read_csv(OPT / "crabnet_mo_campaigns.csv")
MO = {"random": "Random search", "sobol": "Sobol", "nsga2": "NSGA-II", "bofire_mobo": "BoFire (qLogNEHVI)"}
rows = []
for m__, lab in MO.items():
    r_ = mo_s[mo_s["method"] == m__].iloc[0]
    c_ = mo_c[mo_c["method"] == m__]
    d_ = "" if pd.isna(r_["minus_random"]) else f"{r_['minus_random']:.3f} [{r_['minus_random_ci_lo']:.3f}, {r_['minus_random_ci_hi']:.3f}]".replace("-", "$-$")
    rows.append([lab, len(c_), f"{r_['mean']:.3f} [{r_['ci_lo']:.3f}, {r_['ci_hi']:.3f}]", d_, f"{c_['front_points'].mean():.1f}"])
table("mo", "@{}lrrrr@{}", ["Strategy", "Campaigns", "Hypervolume share [95\\% CI]", "Minus random [95\\% CI]", "Front points"], rows)
# hypervolume reference point: share of the best front's hypervolume with the reference moved by 10% of the range
ev = pd.read_csv(OPT / "crabnet_mf_mo_evaluations.csv.gz")
put("mo_evals_rows", len(ev))
steps = ev[(ev["test"] == "crabnet_mf") & (ev["method"] == "bofire_mf")].groupby("seed").apply(lambda g: g.iloc[10:], include_groups=False)
put("bmf_share_19_proposals", (steps["train_frac"] < 0.2).mean(), lambda x: f"{100 * x:.0f}\\%")

# %% S-10 marginals, correlations and Pareto fronts
msum = json.loads((REV / "analysis" / "marginals_summary.json").read_text())
jx = {n: i for i, n in enumerate(NUM)}
ref16 = u[ok][: 2**16].copy()  # the reference of plot_marginals.py: first 65,536 accepted scrambled Sobol points
for n in INT:
    lo, hi = BOUNDS[n]
    ref16[:, jx[n]] = (np.round(lo + ref16[:, jx[n]] * (hi - lo)) - lo) / (hi - lo)
data_u, chain_u = unit(sets), unit(design[design["kept_in_param_df"]])
rows, kc, kdr, kdc = [], {}, {}, {}
for r_ in sorted(msum["ks_table"], key=lambda r: NUM.index(r["hyperparameter"])):
    n = r_["hyperparameter"]
    j = jx[n]
    kdr[n] = stats.ks_2samp(data_u[:, j], ref16[:, j]).statistic
    assert abs(kdr[n] - r_["ks_data_vs_reference"]) < 1e-9, n
    kc[n] = stats.ks_2samp(chain_u[:, j], ref16[:, j]).statistic
    kdc[n] = stats.ks_2samp(data_u[:, j], chain_u[:, j]).statistic
    rows.append([tt(n), f"{r_['ks_data_vs_uniform']:.3f}", f"{r_['ks_reference_vs_uniform']:.3f}", f"{kdr[n]:.3f}", f"{kc[n]:.3f}", f"{kdc[n]:.3f}"])
table("marginals", "@{}lrrrrr@{}", ["Input", "Sets vs uniform", "Sobol vs uniform", "Sets vs Sobol", "Chain vs Sobol", "Sets vs chain"], rows)
for key, d_ in [("dr", kdr), ("cr", kc), ("dc", kdc)]:
    put(f"mg_{key}_median", np.median(list(d_.values())), "{:.3f}")
    put(f"mg_{key}_max", max(d_.values()), "{:.3f}")
    put(f"mg_{key}_max_name", tt(max(d_, key=d_.get)), "{}")
put("mg_dr_N", kdr["N"], "{:.3f}")
put("mg_cr_N", kc["N"], "{:.3f}")
put("mg_chain_n", len(chain_u))
put("mg_ref_n", len(ref16))
put("mg_chain_beats", sum(kc[n] >= kdr[n] for n in NUM))
n1_, n2_ = len(data_u), len(ref16)
put("ks_crit01", stats.kstwo.ppf(0.99, round(n1_ * n2_ / (n1_ + n2_))), "{:.3f}")  # two-sample KS, 1% level
put("rho_se", 1 / np.sqrt(len(sets) - 3), "{:.3f}")
fig, axes = plt.subplots(7, 3, figsize=(W_SI, 8.6), sharex=True, layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.04, hspace=0.03)
edges_ = np.linspace(0, 1, 21)
for ax, n in zip(axes.ravel(), NUM):
    j = jx[n]
    for X_, c, ls, lab in [(data_u, C[0], "-", "deposited sets"), (chain_u, C[1], "--", "hit-and-run chain, regenerated"),
                           (ref16, C[2], ":", "Sobol with rejection")]:  # fmt: skip
        ax.hist(np.clip(X_[:, j], 0, 1), bins=edges_, histtype="step", density=True, color=c, ls=ls, lw=1.2, label=lab)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)  # room for the name
    ax.text(0.03, 0.95, n, transform=ax.transAxes, va="top", fontsize=7.5)
    ax.tick_params(length=2, pad=1)
for ax in axes[-1]:
    ax.set_xlabel("scaled value")
for ax in axes[:, 0]:
    ax.set_ylabel("density")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
fig.savefig(SI / "fig_marginals.pdf")
plt.close(fig)

# correlations between inputs and outputs (set means; runtime on the A100)
a100 = v2[v2["gpu"].str.contains("A100")]
OUTS = {"mae": "MAE", "rmse": "RMSE", "runtime": "Runtime", "model_size": "Model size"}
om = pd.DataFrame({"mae": v2.groupby("set_id")["mae"].mean(), "rmse": v2.groupby("set_id")["rmse"].mean(),
                   "runtime": a100.groupby("set_id")["runtime"].mean(), "model_size": v2.groupby("set_id")["model_size"].first()})  # fmt: skip
XY = sets[NUM].join(om)
rho_io = XY.corr(method="spearman").loc[NUM, list(OUTS)]
rows = [[tt(n)] + [num(rho_io.loc[n, o]) for o in OUTS] for n in NUM]
table("correlations", "@{}lrrrr@{}", ["Input"] + list(OUTS.values()), rows)
put("corr_sets", len(XY))
put("corr_rt_sets", int(om["runtime"].notna().sum()))
for o in OUTS:
    top_ = rho_io[o].abs().sort_values(ascending=False)
    put(f"corr_{o}_top", tt(top_.index[0]), "{}")
    put(f"corr_{o}_top_rho", rho_io.loc[top_.index[0], o], "{:.2f}")
    put(f"corr_{o}_n_above_01", int((top_ > 0.1).sum()))
cc_ = sets[NUM].corr(method="spearman").where(~np.eye(len(NUM), dtype=bool))
constrained_pairs = {("betas1", "betas2"), ("emb_scaler", "pos_scaler")}
pairs_ = [(a, b, cc_.loc[a, b]) for i_, a in enumerate(NUM) for b in NUM[i_ + 1 :]]
free_ = [p_ for p_ in pairs_ if (p_[0], p_[1]) not in constrained_pairs]
worst = max(free_, key=lambda p_: abs(p_[2]))
put("inp_pairs", len(free_))
put("inp_corr_max", abs(worst[2]), "{:.3f}")
put("inp_corr_max_pair", f"{tt(worst[0])} and {tt(worst[1])}", "{}")
for key, X_ in [("sets", data_u), ("chain", chain_u), ("sobol", ref16)]:
    r_ = pd.DataFrame(X_, columns=NUM).corr(method="spearman")
    a_ = np.array([abs(r_.loc[a, b]) for a, b, _ in free_])
    put(f"inp_{key}_max", a_.max(), "{:.3f}")
    put(f"inp_{key}_n05", int((a_ > 0.05).sum()))
put("inp_corr_betas", cc_.loc["betas1", "betas2"], "{:.2f}")
put("inp_corr_scalers", cc_.loc["emb_scaler", "pos_scaler"], "{:.2f}")
# categorical inputs: medians of the set means per level
rows, cat_dev = [], []
cat_sets = v2.drop_duplicates("set_id").set_index("set_id")[["bias", "criterion", "elem_prop"]].join(om)
for c_ in ["bias", "criterion", "elem_prop"]:
    for lev, g in cat_sets.groupby(c_):
        chain_share = (design.loc[design["kept_in_param_df"], c_].astype(str) == str(lev)).mean()
        cat_dev.append((abs(len(g) / len(cat_sets) - 1 / cat_sets[c_].nunique()), abs(chain_share - 1 / cat_sets[c_].nunique())))
        rows.append([tt(c_), tt(lev), f"{len(g):,}", pct(len(g) / len(cat_sets)), pct(chain_share), f"{g['mae'].median():.3f}",
                     f"{g['rmse'].median():.3f}", f"{g['runtime'].median():.0f}", f"{g['model_size'].median() / 1e6:.2f}"])  # fmt: skip
    rows.append("\\midrule")
put("cat_dev_sets", 100 * max(d_[0] for d_ in cat_dev), "{:.1f}")
put("cat_dev_chain", 100 * max(d_[1] for d_ in cat_dev), "{:.1f}")
table("categorical", "@{}llrrrrrrr@{}", ["Input", "Level", "Sets", "Share", "Chain", "MAE (eV)", "RMSE (eV)", "Runtime (s)", "Size (M)"], rows[:-1])
# Pareto fronts of all pairs of outputs (plot_pareto_fronts.py)
psum = json.loads((REV / "analysis" / "pareto_summary.json").read_text())
PAIR = {"mae-rmse": "MAE, RMSE", "mae-runtime": "MAE, runtime", "mae-model_size": "MAE, model size", "rmse-runtime": "RMSE, runtime",
        "rmse-model_size": "RMSE, model size", "runtime-model_size": "runtime, model size"}  # fmt: skip
rows = [[lab, num(psum['rawdata'][k]['spearman']), psum["rawdata"][k]["n_front"],
         num(psum['surrogate'][k]['spearman']), psum["surrogate"][k]["n_front"]] for k, lab in PAIR.items()]  # fmt: skip
table("pareto", "@{}lrrrr@{}", ["Outputs", "$\\rho$, data", "Front, data", "$\\rho$, surrogate", "Front, surrogate"], rows)
put("pareto_sets", psum["n_sets"])
put("pareto_rho_diff", psum["max_abs_spearman_difference"], "{:.3f}")
for p_ in ["(a)", "(b)", "(c)", "(d)"]:
    z_ = psum["zoom"][p_]
    k_ = p_.strip("()")
    put(f"zoom_{k_}_n", z_["n_shown"])
    put(f"zoom_{k_}_front", z_["n_front"])
    put(f"zoom_{k_}_rho", z_["spearman_shown"], "{:.2f}")
put("zoom_mae_lo", psum["zoom"]["window_mae"][0], "{:.2f}")
put("zoom_mae_hi", psum["zoom"]["window_mae"][1], "{:.2f}")
put("zoom_rmse_lo", psum["zoom"]["window_rmse"][0], "{:.2f}")
put("zoom_rmse_hi", psum["zoom"]["window_rmse"][1], "{:.2f}")
b_ = psum["best_sets_by_mae"]
for i_ in range(2):
    put(f"best{i_}_set", b_[i_]["set_id"], "{}")
    put(f"best{i_}_mae", b_[i_]["mae"], "{:.3f}")
    put(f"best{i_}_rmse", b_[i_]["rmse"], "{:.3f}")
    put(f"best{i_}_tf", b_[i_]["train_frac"], "{:.2f}")
put("best_l2_mae", psum["best_by_loss"]["RobustL2"]["mae"], "{:.3f}")
put("best_l2_rmse", psum["best_by_loss"]["RobustL2"]["rmse"], "{:.3f}")
put("best_rmse_set", psum["best_sets_by_rmse"][0]["set_id"], "{}")
put("commit_pareto_zoom", git("log", "-1", "--format=%h", "--", "reports/crabnet_hyperparameter_immi/figures/pareto_mae_rmse_zoom.pdf").strip(), "{}")

# %% S-11 data and code map
IMMI = "reports/crabnet_hyperparameter_immi"
SCR = "scripts/crabnet_hyperparameter"
OC = f"{IMMI}/revision/optimizer_comparison"


def path_(p):
    return "\\path{" + p + "}"


def last(p):
    return git("log", "-1", "--format=%h", "--", p).strip()


MAP = [  # item, file, script, inputs
    ("Fig.~\\ref{ms-fig:histograms}", f"{IMMI}/figures/histograms_panel.pdf", f"{SCR}/plot_histograms.py", "table v2, v1 CSV"),
    ("Fig.~\\ref{ms-fig:pareto}", f"{IMMI}/figures/pareto_fronts.pdf", f"{SCR}/plot_pareto_fronts.py", "table v2, monotone surrogate"),
    ("Fig.~\\ref{ms-fig:fidelity}", f"{IMMI}/figures/fidelity_measured.pdf", f"{SCR}/paired_fidelity.py", f"{IMMI}/revision/paired_fidelity/paired_runs_all.csv.gz"),
    ("Fig.~\\ref{ms-fig:noise}", f"{IMMI}/figures/noise_ablation.pdf", f"{SCR}/noise_ablation.py", "table v2"),
    ("Fig.~\\ref{ms-fig:optimizers}", f"{IMMI}/figures/optimizer_crabnet_convergence.pdf", f"{SCR}/optimizer_benchmark.py", f"{OC}/results/"),
    ("Fig.~\\ref{ms-fig:comparison}", f"{IMMI}/figures/optimizer_comparison.pdf", f"{SCR}/optimizer_benchmark.py", f"{OC}/results/"),
    ("Fig.~\\ref{ms-fig:mfmo}", f"{IMMI}/figures/optimizer_crabnet_mf_mo.pdf", f"{SCR}/optimizer_benchmark.py", f"{OC}/results/crabnet_mf*"),
    ("Table~\\ref{ms-tab:surrogates}", f"{IMMI}/manuscript.tex", "typed", f"{IMMI}/revision/paired_fidelity/selection_result.json"),
    ("Table~\\ref{ms-tab:records}", f"{IMMI}/manuscript.tex", "typed", "Zenodo records 2 and 3"),
    ("Table~\\ref{ms-tab:dictionary}", f"{IMMI}/manuscript.tex", "typed", "data/processed/crabnet_hyperparameter/data_dictionary.csv"),
    ("Table~\\ref{ms-tab:benchmarks}", f"{OC}/feature_table.tex", "typed", "the benchmarks' sources"),
    ("Table~\\ref{ms-tab:mf}", f"{IMMI}/manuscript.tex", f"{OC}/tools/fill.py", f"{OC}/results/crabnet_mf_summary.csv"),
    ("Fig.~\\ref{fig:si-scorecard}", f"{IMMI}/figures/constraint_duck_test_scorecard.pdf", f"{SCR}/plot_constraint_scorecard.py", "metrics from \\texttt{constraint\\_duck\\_test.py} (monotone surrogate, Materials Project 2026.04.13)"),
    ("Fig.~\\ref{fig:si-convergence}", f"{IMMI}/figures/optimizer_convergence.pdf", f"{SCR}/optimizer_benchmark.py", f"{OC}/results/"),
    ("Fig.~\\ref{fig:si-zoom}", f"{IMMI}/figures/pareto_mae_rmse_zoom.pdf", f"{SCR}/plot_pareto_fronts.py", "table v2, monotone surrogate"),
]  # fmt: skip
rows = []
for item, f_, s_, d_ in MAP:
    txt = lambda x: x if " " in x or x == "typed" else path_(x)
    src_ = d_ if f_.endswith("manuscript.tex") else f_  # a table typed in the manuscript: the commit of its input
    rows.append([item, path_(f_.replace(IMMI + "/", "")), txt(s_.replace(IMMI + "/", "").replace(SCR + "/", "")),
                 txt(d_.replace(IMMI + "/", "")), "" if " " in src_ else "\\texttt{" + last(src_) + "}"])  # fmt: skip
table("map", "@{}>{\\raggedright}p{0.07\\linewidth}>{\\raggedright}p{0.27\\linewidth}>{\\raggedright}p{0.25\\linewidth}>{\\raggedright}p{0.28\\linewidth}l@{}",
      ["Item", "File", "Script", "Inputs", "Commit"], rows)  # fmt: skip
put("map_make_si_commit", last(f"{IMMI}/make_si.py"), "{}")
for s_ in sorted({m_[2] for m_ in MAP if m_[2] != "typed"}):
    put("last_" + Path(s_).stem, last(s_), "{}")
# deposited files with their MD5 sums, from the Zenodo record metadata
rows = []
for version in ["v1", "v2", "v3"]:
    path = CACHE / version / "record.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"https://zenodo.org/api/records/{RECORDS[version]}", path)
    rec = json.loads(path.read_text())
    put(f"rec_{version}_date", rec["metadata"]["publication_date"], "{}")
    put(f"rec_{version}_files", len(rec["files"]))
    prev = {} if version == "v1" else {f_["key"]: f_["checksum"] for f_ in json.loads((CACHE / {"v2": "v1", "v3": "v2"}[version] / "record.json").read_text())["files"]}
    for f_ in sorted(rec["files"], key=lambda f_: f_["key"]):
        if prev.get(f_["key"]) == f_["checksum"]:
            continue  # unchanged from the previous version
        size = f_["size"]
        size_ = f"{size / 1e9:.2f} GB" if size > 1e9 else f"{size / 1e6:.1f} MB" if size > 1e6 else f"{size / 1e3:.1f} kB"
        rows.append([f"{version[1]} ({RECORDS[version]})", tt(f_["key"]), size_, "\\texttt{" + f_["checksum"].split(":")[1] + "}"])
    rows.append("\\midrule")
table("deposits", "@{}llrl@{}", ["Version (record)", "File", "Size", "MD5"], rows[:-1])
put("rec_v3_unchanged", sum(1 for f_ in json.loads((CACHE / "v3/record.json").read_text())["files"]
                            if f_["checksum"] in {g["checksum"] for g in json.loads((CACHE / "v2/record.json").read_text())["files"]}))  # fmt: skip

# %% write values
(SI / "values.json").write_text(json.dumps(V, indent=1, sort_keys=True) + "\n")
lines = ["% written by make_si.py; do not edit"]
lines += [f"\\sivaldef{{{k}}}{{{v}}}" for k, v in sorted(V.items())]
(SI / "numbers.tex").write_text("\n".join(lines) + "\n")
print(len(V), "values")
