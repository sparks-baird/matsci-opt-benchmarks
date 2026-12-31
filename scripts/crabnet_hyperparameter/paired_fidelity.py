"""Paired train_frac runs: how well cheap CrabNet runs predict full-fidelity results.

Each v2 hyperparameter set was trained at one train_frac, so the fidelity correlations
in the paper came from a surrogate. This design trains about 500 sets at train_frac =
1/9, 1/3 and 1, three times each, with a new sample seed for every run, using the v2
code (a new network per Matbench fold), environment and GPU type (A100). Groups:

- random: 250 sets drawn uniformly from the feasible space (get_parameters and its two
  constraints; integer hyperparameters rounded, choices equally likely)
- good_rf, good_hgbr: 125 sets each, drawn at random from the 2% of a pool of 200,000
  feasible sets with the lowest MAE predicted at train_frac = 1 (rank 0.5) by the v2
  random forest or the v2 gradient boosting surrogate. A set in both lists is drawn
  only once.

    python paired_fidelity.py design SURROGATE_DIR RERUN_DIR

writes RERUN_DIR/paired_fidelity/manifest.csv for ``rerun.py run --design
paired_fidelity``. Runs are grouped in units of one set and one repeat (its three
fidelities), and units are packed, longest first by the gradient boosting runtime
prediction, into array tasks of about --hours of A100 time, with the tasks of repeat 0
first.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["design"])
parser.add_argument("surrogate_dir", type=Path)
parser.add_argument("rerun_dir", type=Path)
parser.add_argument("--hours", type=float, default=0.75)
parser.add_argument("--seed", type=int, default=2026)
args = parser.parse_args()

FIDELITIES = [1 / 9, 1 / 3, 1.0]
REPEATS = 3
SPACE = {
    "N": (1, 10), "alpha": (0.0, 1.0), "d_model": (100, 1024),
    "dim_feedforward": (1024, 4096), "dropout": (0.0, 1.0), "emb_scaler": (0.0, 1.0),
    "eps": (1e-7, 1e-4), "epochs_step": (5, 20), "fudge": (0.0, 0.1), "heads": (1, 10),
    "k": (2, 10), "lr": (1e-4, 6e-3), "pe_resolution": (2500, 10000),
    "ple_resolution": (2500, 10000), "pos_scaler": (0.0, 1.0),
    "weight_decay": (0.0, 1.0), "batch_size": (32, 256), "out_hidden4": (32, 512),
    "betas1": (0.5, 0.9999), "betas2": (0.5, 0.9999),
}  # get_parameters(), without train_frac  # fmt: skip
CHOICES = {
    "bias": [False, True],
    "criterion": ["RobustL1", "RobustL2"],
    "elem_prop": ["mat2vec", "magpie", "onehot"],
}
FEATURES = [*SPACE, "train_frac", "bias", "use_RobustL1", "elem_prop_magpie",
            "elem_prop_mat2vec", "elem_prop_onehot"]  # fmt: skip


def draw(rng, n):
    # uniform on the feasible space, by rejection (about half the draws are feasible)
    out = []
    while sum(map(len, out)) < n:
        df = pd.DataFrame(
            {
                k: np.rint(rng.uniform(lo - 0.5, hi + 0.5, 4 * n)).clip(lo, hi).astype(int)
                if isinstance(lo, int)
                else rng.uniform(lo, hi, 4 * n)
                for k, (lo, hi) in SPACE.items()
            }
        )
        for k, values in CHOICES.items():
            df[k] = np.array(values, dtype=object)[rng.integers(0, len(values), len(df))]
        ok = (df["betas1"] <= df["betas2"]) & (df["emb_scaler"] + df["pos_scaler"] <= 1)
        out.append(df[ok])
    return pd.concat(out, ignore_index=True).head(n)


def features(df, train_frac, rank=None):
    X = df[list(SPACE)].astype(float).assign(train_frac=train_frac)
    X["bias"] = df["bias"].astype(int)
    X["use_RobustL1"] = (df["criterion"] == "RobustL1").astype(int)
    for prop in ["magpie", "mat2vec", "onehot"]:
        X[f"elem_prop_{prop}"] = (df["elem_prop"] == prop).astype(int)
    return X if rank is None else X.assign(**{rank: 0.5})


rng = np.random.default_rng(args.seed)
random_sets = draw(rng, 250).assign(group="random")

pool = draw(rng, 200_000)
top = {}
for name in ["rf", "hgbr"]:
    model = joblib.load(args.surrogate_dir / name / "mae.pkl")
    pool[f"pred_mae_{name}"] = model.predict(features(pool, 1.0, "mae_rank"))
    pool[f"pool_rank_{name}"] = pool[f"pred_mae_{name}"].rank(method="first").astype(int)
    top[name] = pool.index[pool[f"pool_rank_{name}"] <= 0.02 * len(pool)]
    del model
picked = []
for name in ["rf", "hgbr"]:
    candidates = np.setdiff1d(top[name], picked)
    picked.extend(rng.choice(candidates, 125, replace=False))
good_sets = pool.loc[picked].assign(group=["good_rf"] * 125 + ["good_hgbr"] * 125)

sets = pd.concat([random_sets, good_sets], ignore_index=True)
for name in ["rf", "hgbr"]:  # predictions for the random sets too
    model = joblib.load(args.surrogate_dir / name / "mae.pkl")
    sets[f"pred_mae_{name}"] = model.predict(features(sets, 1.0, "mae_rank"))
    del model
sets.insert(0, "set_id", np.arange(len(sets)))

runs = sets.loc[sets.index.repeat(REPEATS * len(FIDELITIES))].reset_index(drop=True)
runs["repeat"] = np.tile(np.repeat(np.arange(REPEATS), len(FIDELITIES)), len(sets))
runs["train_frac"] = np.tile(FIDELITIES, REPEATS * len(sets))
runs["fidelity"] = runs["train_frac"].map({1 / 9: "1/9", 1 / 3: "1/3", 1.0: "1"})
# a new seed for every run (v1 and v2 used 0 to 999)
runs["sample_seed"] = rng.choice(np.arange(1000, 1_000_000), len(runs), replace=False)
runtime = joblib.load(args.surrogate_dir / "hgbr" / "runtime.pkl")
runs["pred_runtime_hgbr"] = runtime.predict(
    features(runs, runs["train_frac"].to_numpy(), "runtime_rank")
)

# units of one set and repeat, longest first, each to the least loaded task; the tasks
# of repeat 0 come first, then repeat 1, then repeat 2, so an unfinished campaign still
# has every set at every fidelity
unit = runs.groupby(["repeat", "set_id"])["pred_runtime_hgbr"].sum()
task, loads = {}, []
for r in range(REPEATS):
    load = np.zeros(int(np.ceil(unit.loc[r].sum() / 3600 / args.hours)))
    for s in unit.loc[r].sort_values(ascending=False).index:
        i = load.argmin()
        task[(s, r)] = len(loads) + i
        load[i] += unit.loc[(r, s)]
    loads.extend(load)
load = np.array(loads)
runs["task"] = [task[k] for k in zip(runs["set_id"], runs["repeat"])]
runs = runs.sort_values(["task", "repeat", "set_id", "train_frac"]).reset_index(drop=True)
runs.insert(0, "run_id", np.arange(len(runs)))

out = args.rerun_dir / "paired_fidelity" / "manifest.csv"
assert not (out.parent / "results").exists(), f"{out.parent} has results; leave them"
out.parent.mkdir(parents=True, exist_ok=True)
runs.to_csv(out, index=False)
sets.to_csv(out.parent / "sets.csv", index=False)
print(runs.groupby("group")["set_id"].nunique().to_dict())
print(f"{len(runs)} runs, {runs['pred_runtime_hgbr'].sum() / 3600:.0f} predicted A100 hours")
print(runs.groupby(["group", "fidelity"])["pred_runtime_hgbr"].median().round(0).unstack())
print(f"{len(load)} tasks, predicted hours per task: median {np.median(load) / 3600:.2f}, max {load.max() / 3600:.2f}")
print(sets.groupby("group")[["pred_mae_rf", "pred_mae_hgbr"]].median().round(3))
