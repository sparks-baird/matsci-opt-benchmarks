"""Refit the CrabNet benchmark surrogates on the v2 data and score them on held-out sets.

Two released methods, both on the 27-column layout of
``notebooks/crabnet_hyperparameter/1.2-jp-surrogate.ipynb`` and of the HuggingFace Space
(``FEATURES`` plus the output's percentile rank; model size has no rank):

- ``rf``: ``RandomForestRegressor(random_state=13)``, the method of
  ``surrogate_models.pkl`` in the v1 Zenodo record
- ``hgbr``: ``HistGradientBoostingRegressor(random_state=13)`` tuned by the
  ``RandomizedSearchCV`` of the Space's ``train_surrogate.py``
  (``surrogate_models_hgbr_opt.pkl``)

A third method, ``hgbr_mono``, is a candidate for the paired-fidelity comparison: the
settings that the ``hgbr`` search picked (``hgbr_<DATA>_<OUTPUT>.json`` in HGBR_JSON_DIR,
the ``heldout/`` folder of the released surrogates), with MAE and RMSE constrained to
decrease and runtime to increase with ``train_frac``, and each output to increase with its
own rank. Its runtime model is fit on log runtime, because fit on seconds the gradient
boosting models predict negative runtimes for some sets at small ``train_frac``.

Held-out accuracy uses ``GroupKFold(5)`` over hyperparameter sets, as in the notebook,
with the same splits for the v1 and v2 values of the same runs. The hgbr folds reuse the
hyperparameters that its search picked on all runs. Runtime uses the A100 runs only
(the same runs for v1). v1 ranks are recomputed from the v1 values in the same way as
the v2 ranks.

Usage::

    python fit_surrogates_v2.py fit METHOD DATA OUTPUT TABLE V1_CSV OUT_DIR
    python fit_surrogates_v2.py assemble OUT_DIR

METHOD is rf or hgbr, DATA is v1 or v2, OUTPUT is mae, rmse, runtime or model_size.
``fit`` writes OUT_DIR/METHOD/DATA_OUTPUT.json (held-out scores),
OUT_DIR/METHOD/DATA_OUTPUT_heldout.parquet (held-out predictions) and, for v2,
OUT_DIR/METHOD/OUTPUT.pkl (the model fit on all runs). ``assemble`` collects the scores
into OUT_DIR/heldout_accuracy.csv and writes the four v2 models of each method into one
dictionary, as in the released files.
"""

import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

A100 = "NVIDIA A100-SXM4-80GB"
OUTPUTS = ["mae", "rmse", "model_size", "runtime"]
FEATURES = [
    "N", "alpha", "d_model", "dim_feedforward", "dropout", "emb_scaler", "eps",
    "epochs_step", "fudge", "heads", "k", "lr", "pe_resolution", "ple_resolution",
    "pos_scaler", "weight_decay", "batch_size", "out_hidden4", "betas1", "betas2",
    "train_frac", "bias", "use_RobustL1", "elem_prop_magpie", "elem_prop_mat2vec",
    "elem_prop_onehot",
]  # fmt: skip
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))


def load(data, output, table_path, v1_csv):
    df = pd.read_parquet(table_path)
    if os.environ.get("SMOKE"):  # quick test on the first SMOKE sets
        df = df[df["set_id"] < int(os.environ["SMOKE"])].reset_index(drop=True)
    if output == "runtime":
        df = df[df["gpu"] == A100].reset_index(drop=True)
    if data == "v1":
        v1 = pd.read_csv(v1_csv, usecols=OUTPUTS)
        df[OUTPUTS] = v1.loc[df["v1_row"], OUTPUTS].to_numpy()
        for col in ["mae", "rmse", "runtime"]:
            rank = df[col].round(6).groupby(df["set_id"]).rank(method="dense", pct=True)
            df[f"{col}_rank"] = rank
    df["bias"] = df["bias"].astype(int)
    df["use_RobustL1"] = (df["criterion"] == "RobustL1").astype(int)
    for prop in ["magpie", "mat2vec", "onehot"]:
        df[f"elem_prop_{prop}"] = (df["elem_prop"] == prop).astype(int)
    cols = FEATURES + ([] if output == "model_size" else [f"{output}_rank"])
    return df[cols], df[output], df["set_id"], df["run_id"]


def hgbr_search(X, y):
    # train_surrogate.py of the HuggingFace Space, model_type="hgbr"
    param_dist = {
        "max_iter": randint(100, 200),
        "max_leaf_nodes": [None, 30, 50],
        "learning_rate": uniform(0.01, 0.1),
    }
    search = RandomizedSearchCV(
        HistGradientBoostingRegressor(random_state=13),
        param_dist,
        n_iter=10,
        cv=5,
        scoring="neg_mean_squared_error",
        random_state=13,
        n_jobs=N_JOBS,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def fit(method, data, output, table_path, v1_csv, out_dir):
    out_dir = Path(out_dir) / method
    out_dir.mkdir(parents=True, exist_ok=True)
    X, y, groups, run_id = load(data, output, table_path, v1_csv)
    info = {"method": method, "data": data, "output": output, "n_runs": len(y)}
    info.update(n_sets=int(groups.nunique()), features=list(X.columns))
    info.update(sklearn=sklearn.__version__, n_jobs=N_JOBS)

    t0 = time.time()
    params = {}
    if method == "hgbr":
        model, params = hgbr_search(X, y)
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
        info["params"] = params
    elif method == "hgbr_mono":
        # the released hgbr settings, monotone in train_frac and in the output's own rank
        hgbr = Path(os.environ["HGBR_JSON_DIR"])  # heldout/ of the released surrogates
        params = json.loads((hgbr / f"hgbr_{data}_{output}.json").read_text())["params"]
        if output != "model_size":
            params["monotonic_cst"] = {
                "train_frac": 1 if output == "runtime" else -1,
                f"{output}_rank": 1,
            }
        info["params"] = params
        model = HistGradientBoostingRegressor(random_state=13, **params)
        if output == "runtime":  # on the log scale, so that predicted runtimes stay positive
            model = TransformedTargetRegressor(model, func=np.log, inverse_func=np.exp, check_inverse=False)
        model.fit(X, y)
    elif data == "v2":
        model = RandomForestRegressor(random_state=13, n_jobs=N_JOBS).fit(X, y)
    if data == "v2":
        joblib.dump(model, out_dir / f"{output}.pkl", compress=3)
    info["full_fit_seconds"] = round(time.time() - t0, 1)

    folds, held = [], []
    for i, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
        if method == "rf":
            m = RandomForestRegressor(random_state=13, n_jobs=N_JOBS)
        elif method == "hgbr_mono":
            m = clone(model)
        else:
            m = HistGradientBoostingRegressor(random_state=13, **params)
        m.fit(X.iloc[tr], y.iloc[tr])
        pred = m.predict(X.iloc[te])
        yt = y.iloc[te].to_numpy()
        folds.append(
            {
                "mae": mean_absolute_error(yt, pred),
                "rmse": float(np.sqrt(mean_squared_error(yt, pred))),
                "r2": r2_score(yt, pred),
                "n_test": len(te),
            }
        )
        held.append(pd.DataFrame({"run_id": run_id.iloc[te], "fold": i, "y_true": yt, "y_pred": pred}))
        del m
    info["folds"] = folds
    for k in ["mae", "rmse", "r2"]:
        vals = [f[k] for f in folds]
        info[f"{k}_mean"], info[f"{k}_sd"] = float(np.mean(vals)), float(np.std(vals))
    info["seconds"] = round(time.time() - t0, 1)
    pd.concat(held).to_parquet(out_dir / f"{data}_{output}_heldout.parquet", index=False)
    (out_dir / f"{data}_{output}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k not in ("folds", "features")}))


def assemble(out_dir):
    out_dir = Path(out_dir)
    rows = []
    for f in sorted(out_dir.glob("*/v*_*.json")):
        info = json.loads(f.read_text())
        rows.append({k: info[k] for k in ["method", "output", "data", "n_runs", "n_sets"]})
        rows[-1].update({k: info[f"{k}_mean"] for k in ["mae", "rmse", "r2"]})
        rows[-1].update(mae_sd=info["mae_sd"], params=json.dumps(info.get("params", {})))
    acc = pd.DataFrame(rows).sort_values(["method", "output", "data"])
    acc.to_csv(out_dir / "heldout_accuracy.csv", index=False)
    print(acc.to_string(index=False))
    names = {"rf": "surrogate_models.pkl", "hgbr": "surrogate_models_hgbr_opt.pkl"}
    for method, name in names.items():
        models = {o: joblib.load(out_dir / method / f"{o}.pkl") for o in OUTPUTS}
        joblib.dump(models, out_dir / method / name, compress=3)
        print(method, name, round((out_dir / method / name).stat().st_size / 1e9, 2), "GB")


if sys.argv[1] == "fit":
    fit(*sys.argv[2:8])
else:
    assemble(sys.argv[2])
