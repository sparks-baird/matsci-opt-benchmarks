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

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.stats import qmc  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "axes.edgecolor": "#666666",
        "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919",
        "axes.labelcolor": "#191919", "lines.linewidth": 1.5, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    }
)  # fmt: skip
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#666666"
REV = HERE / "revision"
OPT = REV / "optimizer_comparison" / "results"
V = {}  # in-text values, written to si/numbers.tex


def put(key, value, fmt="{:,}"):
    text = fmt.format(value) if isinstance(fmt, str) else fmt(value)
    V[key] = "$-$" + text[1:] if text.startswith("-") else text
    return value


def tt(name):
    return "\\texttt{" + str(name).replace("_", "\\_") + "}"


def table(name, spec, header, rows):
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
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
    ax.hist(nn[key], bins=bins, histtype="step", color=c, lw=1.5, label=label)
ax.set_xscale("log")
ax.set_xlabel("distance to the nearest other point (unit cube)")
ax.set_ylabel("points")
ax.legend(loc="upper left")
fig.savefig(SI / "fig_design_nn.pdf")
plt.close(fig)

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

fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1, 1, 1.3]})
ax = axs[0]
ax.bar(np.arange(5) - 0.2, obs, width=0.4, color=C[0], label="observed")
ax.bar(np.arange(5) + 0.2, exp, width=0.4, color=C[1], label="binomial")
ax.set_xlabel("completed session B runs")
ax.set_ylabel("points completed in session A")
ax.legend()
ax.set_title("(a)", loc="left")
ax = axs[1]
ax.plot(np.arange(1, 11), 100 * by_dec.to_numpy(), "o-", color=C[0], ms=4)
ax.axhline(100 * pb, color=GREY, ls="--", lw=1)
ax.set_ylim(70, 90)
ax.set_xticks(range(1, 11))
ax.set_xlabel("tenth of session A runtime (1 = fastest)")
ax.set_ylabel("session B runs completed (%)")
ax.set_title("(b)", loc="left")
ax = axs[2]
order = smd.sort_values()
ax.axvspan(-2 * se_smd, 2 * se_smd, color="#e6e6e6", lw=0)
ax.plot(order.to_numpy(), np.arange(len(order)), "o", color=C[0], ms=3)
ax.set_yticks(np.arange(len(order)))
ax.set_yticklabels([s.replace("_", " ") for s in order.index], fontsize=5)
ax.axvline(0, color=GREY, lw=0.8)
ax.set_xlabel("standardized difference, B only minus both")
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

fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3))
ax = axs[0]
edges = np.linspace(0.01, 1.0, 21)
mid = 0.5 * (edges[1:] + edges[:-1])
for o, c in [("mae", C[0]), ("rmse", C[1])]:
    r = (sm[o] / sm[f"v1_{o}"]).groupby(pd.cut(sm["tf"], edges, include_lowest=True), observed=False)
    q = r.quantile([0.25, 0.5, 0.75]).unstack()
    ax.fill_between(mid, q[0.25], q[0.75], color=c, alpha=0.2, lw=0)
    ax.plot(mid, q[0.5], color=c, label=o.upper())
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
    rows.append([o.upper() if o != "runtime" else "Runtime", unit_, f.format(q5), f.format(q50), f.format(q95), f"{q95 / q5:.0f}", f"{rho:.2f}", f"{stats.skew(z):.2f}"])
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
rows = []
for m_, lab in LABEL.items():
    row = [lab]
    for o, f in [("mae", "{:.4f}"), ("runtime", "{:.2f}")]:
        s_ = na[o]["scores"][m_]
        row += [f.format(s_["crps_mean"]), pct(s_["coverage80"], 0), pct(s_["coverage90"], 0)]
    rows.append(row)
table(
    "noisemodels",
    "@{}lrrrrrr@{}",
    ["Model", "MAE CRPS (eV)", "80\\%", "90\\%", "Runtime CRPS (s)", "80\\%", "90\\%"],
    rows,
)
for o in ["mae", "runtime"]:
    for dk in ["crps_diff_m1_minus_m2", "crps_diff_m1_minus_m3", "crps_diff_m3_minus_m2"]:
        d_ = na[o]["scores"][dk]
        f = "{:.4f}" if o == "mae" else "{:.2f}"
        put(f"abl_{o}_{dk[10:]}", d_["mean"], f)
        put(f"abl_{o}_{dk[10:]}_lo", d_["ci95"][0], f)
        put(f"abl_{o}_{dk[10:]}_hi", d_["ci95"][1], f)
    put(f"abl_{o}_m3_rho", na[o]["heteroskedasticity"]["m3_test_spearman_pred_vs_obs_group_sd"], "{:.2f}")
    put(f"abl_{o}_pooled_sd", na[o]["scores"]["pooled_sd"], "{:.4f}" if o == "mae" else "{:.1f}")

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

fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.95))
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
    ax.set_title(f"{lab}, R$^2$ {h['r2']:.3f}", fontsize=7)
    ax.set_xlabel(("log$_{10}$ measured" if logs else "measured"), fontsize=7)
    if ax is axs[0]:
        ax.set_ylabel("held-out prediction", fontsize=7)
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
            int(r_["saasbo_better"]), f"{r_['wilcoxon_p']:.2g}",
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
                 f"{d_:.3f} [{lo_:.3f}, {hi_:.3f}]".replace("-", "$-$"), f"{r_['wilcoxon_p' if what == 'found' else 'wilcoxon_p_incumbent']:.2g}"])  # fmt: skip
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

# %% write values
(SI / "values.json").write_text(json.dumps(V, indent=1, sort_keys=True) + "\n")
lines = ["% written by make_si.py; do not edit"]
lines += [f"\\sivaldef{{{k}}}{{{v}}}" for k, v in sorted(V.items())]
(SI / "numbers.tex").write_text("\n".join(lines) + "\n")
print(len(V), "values")
