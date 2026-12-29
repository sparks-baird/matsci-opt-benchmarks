"""Build the v2 CrabNet hyperparameter table from the BYU ORC rerun.

v2 reran the 173,203 deposited v1 runs (``sobol_regression.csv``, Zenodo
10.5281/zenodo.7694268) with a new CrabNet network for every Matbench fold. In v1, one
network was trained on the five folds in turn, so folds 1 to 4 were scored on
compositions it had already trained on. ``results_v2.csv`` is the output of
``byu_rc/rerun.py collect --design full`` (one row per run).

Writes, into OUT_DIR:

- ``crabnet_hyperparameter_v2.parquet`` (zstd) and ``crabnet_hyperparameter_v2.csv``:
  one row per run, sorted by set and run, with the columns in ``DICTIONARY``
- ``data_dictionary.csv``: column, type, units and description

The percentile ranks follow ``notebooks/crabnet_hyperparameter/1.1-sgb-data-preparation
.ipynb``: values rounded to 6 decimals, dense rank within the hyperparameter set,
divided by the number of distinct values. ``runtime_rank`` uses the A100 runs only.

Usage::

    python scripts/crabnet_hyperparameter/prepare_v2_table.py results_v2.csv V1_CSV OUT_DIR
"""

import sys
from pathlib import Path

import pandas as pd

src, v1_csv, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)

A100 = "NVIDIA A100-SXM4-80GB"
HP = [
    "N", "alpha", "d_model", "dim_feedforward", "dropout", "emb_scaler", "eps",
    "epochs_step", "fudge", "heads", "k", "lr", "pe_resolution", "ple_resolution",
    "pos_scaler", "weight_decay", "batch_size", "out_hidden4", "betas1", "betas2",
    "bias", "criterion", "elem_prop", "train_frac",
]  # fmt: skip
METRICS = ["mae", "rmse", "mape", "max_error", "runtime"]
FOLD = {f"fold_scores.fold_{k}.{m}": f"fold{k}_{m}" for k in range(5) for m in METRICS}

DICTIONARY = {
    "run_id": ("int", "", "run identifier, 0 to 173202"),
    "set_id": ("int", "", "hyperparameter set identifier (41,543 sets); repeats of a set share it"),
    "v1_row": ("int", "", "row index of the same run in the superseded v1 table sobol_regression.csv"),
    "sample_seed": ("int", "", "seed of the random training subset drawn with train_frac"),
    "N": ("int, 1 to 10", "", "number of attention layers"),
    "alpha": ("float, 0 to 1", "", "Lookahead optimizer step size"),
    "d_model": ("int, 100 to 1024", "", "model (embedding) dimension"),
    "dim_feedforward": ("int, 1024 to 4096", "", "width of the feed-forward sublayers"),
    "dropout": ("float, 0 to 1", "", "dropout probability"),
    "emb_scaler": ("float, 0 to 1", "", "weight of the element embedding; emb_scaler + pos_scaler <= 1"),
    "eps": ("float, 1e-7 to 1e-4", "", "optimizer epsilon"),
    "epochs_step": ("int, 5 to 20", "", "training epochs divided by four"),
    "fudge": ("float, 0 to 0.1", "", "random perturbation of element fractions during training"),
    "heads": ("int, 1 to 10", "", "number of attention heads"),
    "k": ("int, 2 to 10", "", "Lookahead synchronization period"),
    "lr": ("float, 1e-4 to 6e-3", "", "learning rate"),
    "pe_resolution": ("int, 2500 to 10000", "", "resolution of the fractional encoding"),
    "ple_resolution": ("int, 2500 to 10000", "", "resolution of the log fractional encoding"),
    "pos_scaler": ("float, 0 to 1", "", "weight of the fractional encoding; the log fractional encoding receives 1 - emb_scaler - pos_scaler"),
    "weight_decay": ("float, 0 to 1", "", "weight decay"),
    "batch_size": ("int, 32 to 256", "", "batch size"),
    "out_hidden4": ("int, 32 to 512", "", "width of the last hidden layer of the output network (the four layers are 8, 4, 2 and 1 times this)"),
    "betas1": ("float, 0.5 to 0.9999", "", "optimizer beta 1; betas1 <= betas2"),
    "betas2": ("float, 0.5 to 0.9999", "", "optimizer beta 2"),
    "bias": ("boolean", "", "CrabNet bias flag"),
    "criterion": ("RobustL1, RobustL2", "", "loss function"),
    "elem_prop": ("mat2vec, magpie, onehot", "", "element featurization"),
    "train_frac": ("float, 0.01 to 1", "", "fraction of each training split used (fidelity parameter)"),
    "mae": ("float", "eV", "test MAE averaged over the five Matbench folds, with a new network trained for each fold"),
    "rmse": ("float", "eV", "test RMSE averaged over the five Matbench folds"),
    "runtime": ("float", "s", "wall-clock time of the run (all five folds) on the GPU in gpu"),
    "model_size": ("int", "", "number of trainable parameters"),
    "gpu": ("string", "", f"GPU model ({A100} for all but 34 runs: 17 on NVIDIA L40S, 17 on Tesla P100-PCIE-16GB)"),
    "mae_rank": ("float, 0 to 1", "", "dense percentile rank of mae within the runs of the same set"),
    "rmse_rank": ("float, 0 to 1", "", "dense percentile rank of rmse within the runs of the same set"),
    "runtime_rank": ("float, 0 to 1", "", f"dense percentile rank of runtime within the {A100} runs of the same set (empty for the other 34 runs)"),
    "v1_runtime": ("float", "s", "wall-clock time of the same run in v1 on one NVIDIA RTX 2080 Ti"),
}  # fmt: skip
for k in range(5):
    DICTIONARY[f"fold{k}_mae"] = ("float", "eV", f"test MAE on Matbench fold {k}")
    DICTIONARY[f"fold{k}_rmse"] = ("float", "eV", f"test RMSE on Matbench fold {k}")
    DICTIONARY[f"fold{k}_mape"] = (
        "float",
        "",
        f"test mean absolute percentage error on fold {k} as a fraction, over targets with |band gap| > 1e-5 eV (Matbench definition)",
    )
    DICTIONARY[f"fold{k}_max_error"] = ("float", "eV", f"largest absolute test error on fold {k}")
    DICTIONARY[f"fold{k}_runtime"] = ("float", "s", f"time to build, train and score the fold {k} network")

df = pd.read_csv(src).rename(columns=FOLD).sort_values(["set_id", "run_id"])
df = df.reset_index(drop=True)
# results_v2.csv carries v1 set means; take each run's own v1 runtime instead
v1 = pd.read_csv(v1_csv, usecols=["runtime", "model_size"])
assert (v1.loc[df["v1_row"], "model_size"].to_numpy() == df["model_size"]).all()
df["v1_runtime"] = v1.loc[df["v1_row"], "runtime"].to_numpy()
a100 = df["gpu"].eq(A100)
grp = df["set_id"]
for col in ["mae", "rmse"]:
    df[f"{col}_rank"] = df[col].round(6).groupby(grp).rank(method="dense", pct=True)
df["runtime_rank"] = (
    df["runtime"].round(6).where(a100).groupby(grp).rank(method="dense", pct=True)
)
df = df[list(DICTIONARY)]

df.to_parquet(
    out_dir / "crabnet_hyperparameter_v2.parquet",
    compression="zstd",
    compression_level=19,
    index=False,
)
df.to_csv(out_dir / "crabnet_hyperparameter_v2.csv", index=False)
pd.DataFrame(
    [(c, *v) for c, v in DICTIONARY.items()],
    columns=["column", "type and range", "units", "description"],
).to_csv(out_dir / "data_dictionary.csv", index=False)

print(f"{len(df)} runs, {df['set_id'].nunique()} sets, {df.shape[1]} columns")
print("runs by GPU:", df["gpu"].value_counts().to_dict())
print("missing values:", df.drop(columns="runtime_rank").isna().sum().sum())
for f in sorted(out_dir.iterdir()):
    print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")
