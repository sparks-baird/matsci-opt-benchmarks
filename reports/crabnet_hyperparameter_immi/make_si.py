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

# %% design: the version 1 design as Ax 0.2.10 returns it
if MODE == "design":
    import pandas as pd
    from ax import __version__ as ax_version
    from ax.modelbridge.factory import get_sobol
    from ax.service.ax_client import AxClient

    sys.path.insert(0, str(ROOT / "src"))
    from matsci_opt_benchmarks.crabnet_hyperparameter.utils.parameters import get_parameters

    assert ax_version == "0.2.10", ax_version
    parameters, constraints = get_parameters()
    # as in scripts/crabnet_hyperparameter/crabnet_hyperparameter_submitit.py (v0.2.1)
    ax_client = AxClient()
    ax_client.create_experiment(
        name="crabnet_sobol",
        parameters=parameters,
        objective_name="mae",
        minimize=True,
        parameter_constraints=constraints,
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
