"""Held-out error of the three candidate surrogates with close neighbors kept out of training.

The deposited hyperparameter sets come from a hit-and-run chain, so each set has close
neighbors (median distance to the nearest other set 0.07, with the 21 numerical inputs
scaled to [0, 1] by their bounds). Cross-validation grouped by hyperparameter set, as in
``fit_surrogates_v2.py``, therefore mostly tests interpolation between near neighbors.
This script scores the three candidates of the surrogate selection (``rf``, ``hgbr`` and
``hgbr_mono``, with the settings of ``fit_surrogates_v2.py``) in three other ways:

- ``cluster``: GroupKFold(5) over 400 k-means clusters of the 21 scaled numerical inputs
  of the 41,543 sets (about 100 sets per cluster), for every output.
- ``buffer``: MAE only. For each of 3 seeds, 1,000 sets are held out, and every training
  set within a distance r of a held-out set is removed (r = 0, 0.3 and 0.6); controls
  remove the same number of training sets at random.
- ``paired``: models fit on all version 2 runs and scored on the A100 runs of the 250
  random paired sets, which were drawn independently of the design (Zenodo version 3,
  ``paired_fidelity_runs.csv`` and ``paired_fidelity_sets.csv``).

Errors are mean absolute errors over runs, each run predicted with its own percentile rank
among the repeats of its set (at its fidelity for the paired runs), as in criterion 1 of
the selection rule. Runtime uses the A100 runs only.

The gradient boosting settings of ``hgbr`` (and so of ``hgbr_mono``) were picked by the
``RandomizedSearchCV`` of the Space's ``train_surrogate.py`` (repeated in
``fit_surrogates_v2.py``), which scores ten candidates with ``cv=5``, an unshuffled
``KFold`` over the rows. The version 2 table is sorted by set, so the folds are blocks of
sets: repeats stay together (3 of 41,416 sets with more than one run straddle two folds),
but a held-out set's nearest training set is as close as with the split by set (median
distance 0.085). Two more methods check how much the settings matter, with
scikit-learn's default tree size (31 leaves) and learning rate (0.1) and 300 iterations:
``hgbr_def`` (no constraints, runtime on seconds, like ``hgbr``) and ``hgbr_def_mono``
(monotone and log runtime, like ``hgbr_mono``). Their errors grouped by set come from
the ``set`` mode, with the folds of ``fit_surrogates_v2.py``. ``search`` scores the ten
candidates of that search, and the default settings, with the cluster split.

Usage, from the repository root::

    python scripts/crabnet_hyperparameter/heldout_by_cluster.py cluster METHOD OUTPUT OUT_DIR
    python scripts/crabnet_hyperparameter/heldout_by_cluster.py set METHOD OUTPUT OUT_DIR
    python scripts/crabnet_hyperparameter/heldout_by_cluster.py buffer METHOD OUT_DIR
    python scripts/crabnet_hyperparameter/heldout_by_cluster.py paired METHOD OUT_DIR PAIRED_DIR
    python scripts/crabnet_hyperparameter/heldout_by_cluster.py search OUTPUT OUT_DIR
    python scripts/crabnet_hyperparameter/heldout_by_cluster.py summary OUT_DIR PAIRED_DIR

METHOD is rf, hgbr, hgbr_mono, hgbr_def or hgbr_def_mono; OUTPUT is mae, rmse, runtime or
model_size; PAIRED_DIR holds the two paired-run files of the version 3 record.

For the selection rule with the default models added, ``paired`` with ``MODEL_DIR`` set
saves the fitted MAE and runtime models, and ``paired_fidelity.py surrogates`` scores them
on the 4,500 A100 paired runs; its ``surrogate_comparison.json`` is kept in OUT_DIR as
``selection_defaults.json``.
"""

import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import randint, uniform
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, ParameterSampler
from sklearn.neighbors import NearestNeighbors

REPO = Path(__file__).resolve().parents[2]
TABLE = REPO / "data/processed/crabnet_hyperparameter/crabnet_hyperparameter_v2.parquet"
ACC = REPO / "reports/crabnet_hyperparameter_immi/revision/analysis/surrogate_heldout_accuracy.csv"
A100 = "NVIDIA A100-SXM4-80GB"
N_JOBS = int(os.environ.get("N_JOBS", os.cpu_count()))
N_CLUSTERS, N_HELD, SEEDS, RADII = 400, 1000, [0, 1, 2], [0.0, 0.3, 0.6]
ALL_METHODS = ["rf", "hgbr", "hgbr_mono", "hgbr_def", "hgbr_def_mono"]
BOUNDS = {
    "N": (1, 10), "alpha": (0, 1), "d_model": (100, 1024), "dim_feedforward": (1024, 4096),
    "dropout": (0, 1), "emb_scaler": (0, 1), "eps": (1e-7, 1e-4), "epochs_step": (5, 20),
    "fudge": (0, 0.1), "heads": (1, 10), "k": (2, 10), "lr": (1e-4, 6e-3),
    "pe_resolution": (2500, 10000), "ple_resolution": (2500, 10000), "pos_scaler": (0, 1),
    "weight_decay": (0, 1), "batch_size": (32, 256), "out_hidden4": (32, 512),
    "betas1": (0.5, 0.9999), "betas2": (0.5, 0.9999), "train_frac": (0.01, 1.0),
}  # fmt: skip
FEATURES = list(BOUNDS)[:-1] + [
    "train_frac", "bias", "use_RobustL1", "elem_prop_magpie", "elem_prop_mat2vec", "elem_prop_onehot",
]  # fmt: skip


def unit(df):
    """The 21 numerical inputs scaled to [0, 1] by their bounds."""
    return np.column_stack([(df[n].astype(float) - lo) / (hi - lo) for n, (lo, hi) in BOUNDS.items()])


def encode(df):
    df = df.copy()
    df["bias"] = df["bias"].astype(int)
    df["use_RobustL1"] = (df["criterion"] == "RobustL1").astype(int)
    for prop in ["magpie", "mat2vec", "onehot"]:
        df[f"elem_prop_{prop}"] = (df["elem_prop"] == prop).astype(int)
    return df


def load(output):
    df = encode(pd.read_parquet(TABLE))
    if output == "runtime":
        df = df[df["gpu"] == A100].reset_index(drop=True)
    cols = FEATURES + ([] if output == "model_size" else [f"{output}_rank"])
    return df, cols


DEFAULT = {"max_iter": 300}  # scikit-learn defaults otherwise: 31 leaves, learning rate 0.1
# the candidates of the Space's RandomizedSearchCV (n_iter=10, random_state=13)
SEARCH = {"max_iter": randint(100, 200), "max_leaf_nodes": [None, 30, 50], "learning_rate": uniform(0.01, 0.1)}


def model(method, output, params=None):
    """A new, unfitted candidate, with the settings of fit_surrogates_v2.py."""
    if method == "rf":
        return RandomForestRegressor(random_state=13, n_jobs=N_JOBS)
    if params is not None:
        params = dict(params)
    elif method.startswith("hgbr_def"):
        params = dict(DEFAULT)
    else:
        acc = pd.read_csv(ACC)
        row = acc[(acc["method"] == "hgbr") & (acc["data"] == "v2") & (acc["output"] == output)]
        params = json.loads(row["params"].iloc[0])
    if method in ("hgbr", "hgbr_def"):
        return HistGradientBoostingRegressor(random_state=13, **params)
    if output != "model_size":
        params["monotonic_cst"] = {"train_frac": 1 if output == "runtime" else -1, f"{output}_rank": 1}
    m = HistGradientBoostingRegressor(random_state=13, **params)
    if output == "runtime":
        return TransformedTargetRegressor(m, func=np.log, inverse_func=np.exp, check_inverse=False)
    return m


def clusters(out_dir):
    """k-means cluster of each set, computed once and saved."""
    path = Path(out_dir) / "clusters.parquet"
    if not path.exists():
        sets = pd.read_parquet(TABLE).drop_duplicates("set_id").set_index("set_id").sort_index()
        km = KMeans(N_CLUSTERS, n_init=1, random_state=0).fit(unit(sets))
        pd.DataFrame({"set_id": sets.index, "cluster": km.labels_}).to_parquet(path, index=False)
    return pd.read_parquet(path).set_index("set_id")["cluster"]


def best_sets():
    v2 = pd.read_parquet(TABLE, columns=["set_id", "mae"])
    m = v2.groupby("set_id")["mae"].mean()
    return set(m.index[m <= m.quantile(0.1)])


def scores(y, pred, set_id, best):
    out = {"mae": mean_absolute_error(y, pred), "r2": r2_score(y, pred), "n": len(y)}
    inb = np.isin(set_id, list(best))
    if inb.any():
        out["mae_best10"] = mean_absolute_error(y[inb], pred[inb])
    return out


def run_cluster(method, output, out_dir, split="cluster"):
    out_dir = Path(out_dir)
    df, cols = load(output)
    # split "set": the folds of fit_surrogates_v2.py (GroupKFold over sets, same row order)
    groups = df["set_id"].to_numpy() if split == "set" else df["set_id"].map(clusters(out_dir)).to_numpy()
    pred = np.full(len(df), np.nan)
    fold = np.full(len(df), -1)
    t0 = time.time()
    for i, (tr, te) in enumerate(GroupKFold(n_splits=5).split(df, groups=groups)):
        m = model(method, output).fit(df.loc[tr, cols], df.loc[tr, output])
        pred[te] = m.predict(df.loc[te, cols])
        fold[te] = i
        print(method, output, split, "fold", i, round(time.time() - t0), flush=True)
    res = pd.DataFrame({"run_id": df["run_id"].astype("int32"), "fold": fold.astype("int8"), "pred": pred.astype("float32")})
    (out_dir / split).mkdir(parents=True, exist_ok=True)
    enc = {"run_id": "DELTA_BINARY_PACKED", "fold": "DELTA_BINARY_PACKED", "pred": "BYTE_STREAM_SPLIT"}
    table = pa.Table.from_pandas(res.sort_values("run_id"), preserve_index=False)
    pq.write_table(table, out_dir / split / f"{method}_{output}.parquet", use_dictionary=False, compression="zstd", column_encoding=enc)


def run_search(output, out_dir):
    """The ten candidates of the Space's search, and the default settings, scored by cluster."""
    out_dir = Path(out_dir)
    df, cols = load(output)
    groups = df["set_id"].map(clusters(out_dir)).to_numpy()
    folds = list(GroupKFold(n_splits=5).split(df, groups=groups))
    cands = [dict(p) for p in ParameterSampler(SEARCH, n_iter=10, random_state=13)] + [dict(DEFAULT)]
    path = out_dir / "search" / f"{output}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    for k, params in enumerate(cands):
        if any(r["candidate"] == k for r in rows):
            continue
        t0, pred = time.time(), np.full(len(df), np.nan)
        for tr, te in folds:
            m = model("hgbr", output, params).fit(df.loc[tr, cols], df.loc[tr, output])
            pred[te] = m.predict(df.loc[te, cols])
        y = df[output].to_numpy()
        r = {"candidate": k, "source": "search" if k < 10 else "default", "max_iter": params["max_iter"]}
        r |= {"max_leaf_nodes": params.get("max_leaf_nodes", 31), "learning_rate": params.get("learning_rate", 0.1)}
        r |= {"mse": mean_squared_error(y, pred), "mae": mean_absolute_error(y, pred), "seconds": round(time.time() - t0)}
        rows.append(r)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(json.dumps(r, default=float), flush=True)


def run_buffer(method, out_dir):
    out_dir = Path(out_dir)
    df, cols = load("mae")
    sets = df.drop_duplicates("set_id").set_index("set_id").sort_index()
    ids = sets.index.to_numpy()
    U = unit(sets)
    best = best_sets()
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        held = rng.choice(len(ids), N_HELD, replace=False)
        rest = np.setdiff1d(np.arange(len(ids)), held)
        te = df["set_id"].isin(ids[held]).to_numpy()
        variants = []
        for r in RADII:
            if r == 0:
                keep = rest
            else:
                near = NearestNeighbors(radius=r).fit(U[held]).radius_neighbors(U[rest], return_distance=False)
                keep = rest[np.array([len(a) == 0 for a in near])]
            variants.append(("buffer", r, keep))
        for r, keep in [(r, k) for kind, r, k in variants if r > 0]:
            variants.append(("random", r, np.sort(rng.choice(rest, len(keep), replace=False))))
        for kind, r, keep in variants:
            t0 = time.time()
            tr = df["set_id"].isin(ids[keep]).to_numpy()
            m = model(method, "mae").fit(df.loc[tr, cols], df.loc[tr, "mae"])
            pred = m.predict(df.loc[te, cols])
            dist = NearestNeighbors(n_neighbors=1).fit(U[keep]).kneighbors(U[held])[0][:, 0]
            s = scores(df.loc[te, "mae"].to_numpy(), pred, df.loc[te, "set_id"].to_numpy(), best)
            s.update(method=method, seed=seed, kind=kind, radius=r, n_train_sets=len(keep))
            s.update(nn_median=float(np.median(dist)), seconds=round(time.time() - t0, 1))
            rows.append(s)
            print(json.dumps(s), flush=True)
    (out_dir / "buffer").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "buffer" / f"{method}.csv", index=False)


def paired_runs(paired_dir):
    runs = pd.read_csv(Path(paired_dir) / "paired_fidelity_runs.csv")
    runs = runs[(runs["source"] == "a100") & runs["error"].isna()].copy()
    sets = pd.read_csv(Path(paired_dir) / "paired_fidelity_sets.csv")
    hp = [c for c in sets.columns if c in BOUNDS or c in ("bias", "criterion", "elem_prop")]
    runs = runs.merge(sets[["set_id"] + [c for c in hp if c != "train_frac"]], on="set_id")
    for col in ["mae", "rmse", "runtime"]:  # ranks among the repeats of a set at one fidelity
        key = [runs["set_id"], runs["fidelity"]]
        runs[f"{col}_rank"] = runs[col].round(6).groupby(key).rank(method="dense", pct=True)
    return encode(runs).reset_index(drop=True)


def run_paired(method, out_dir, paired_dir):
    out_dir = Path(out_dir) / "paired"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = paired_runs(paired_dir)
    out = runs[["run_id", "set_id", "group", "repeat", "fidelity"]].copy()
    for output in ["mae", "rmse", "runtime", "model_size"]:
        t0 = time.time()
        df, cols = load(output)
        m = model(method, output).fit(df[cols], df[output])
        if os.environ.get("MODEL_DIR") and output in ("mae", "runtime"):  # for paired_fidelity.py surrogates
            Path(os.environ["MODEL_DIR"]).mkdir(parents=True, exist_ok=True)
            joblib.dump(m, Path(os.environ["MODEL_DIR"]) / f"{output}.pkl")
        out[f"pred_{output}"] = m.predict(runs[cols])
        if output != "model_size":
            out[f"pred_{output}_mid"] = m.predict(runs[cols].assign(**{f"{output}_rank": 0.5}))
        print(method, output, "fit on all runs", round(time.time() - t0), flush=True)
    out.to_parquet(out_dir / f"{method}.parquet", index=False)


def summary(out_dir, paired_dir):
    out_dir = Path(out_dir)
    v2 = pd.read_parquet(TABLE)
    best = best_sets()
    lab = clusters(out_dir)
    sets = v2.drop_duplicates("set_id").set_index("set_id").sort_index()
    U = unit(sets)
    pos = pd.Series(np.arange(len(sets)), index=sets.index)
    res = {"n_clusters": N_CLUSTERS, "n_sets": len(sets)}
    size = lab.value_counts()
    res["cluster_size"] = {q: float(size.quantile(q)) for q in (0.1, 0.5, 0.9)}

    # distance from each held-out set to the nearest training set
    def nn_held(groups):
        d = np.empty(len(sets))
        for tr, te in GroupKFold(n_splits=5).split(U, groups=groups):
            d[te] = NearestNeighbors(n_neighbors=1).fit(U[tr]).kneighbors(U[te])[0][:, 0]
        return pd.Series(d, index=sets.index)

    nn = {"set": nn_held(sets.index.to_numpy()), "cluster": nn_held(lab.loc[sets.index].to_numpy())}
    nn["deposited"] = pd.Series(NearestNeighbors(n_neighbors=2).fit(U).kneighbors(U)[0][:, 1], index=sets.index)
    runs = paired_runs(paired_dir)
    prs = runs.drop_duplicates(["set_id", "fidelity"])
    d_p = NearestNeighbors(n_neighbors=1).fit(U).kneighbors(unit(prs))[0][:, 0]
    nn_paired = pd.Series(d_p, index=pd.MultiIndex.from_frame(prs[["set_id", "fidelity"]]))
    rnd = prs["group"].to_numpy() == "random"
    nn["paired_random"] = pd.Series(d_p[rnd])
    res["nn"] = {k: {q: float(v.quantile(q)) for q in (0.1, 0.5, 0.9)} for k, v in nn.items()}

    # cross-validation grouped by set (fit_surrogates_v2.py; rf and hgbr from the released
    # held-out accuracy, the monotone model from make_si.py's refit of the deposited one)
    acc = pd.read_csv(ACC).query("data == 'v2'").set_index(["method", "output"])
    sel = json.loads((REPO / "reports/crabnet_hyperparameter_immi/revision/paired_fidelity/selection_result.json").read_text())
    cv_mono = pd.read_parquet(REPO / "reports/crabnet_hyperparameter_immi/si/data/cv_heldout.parquet")
    res["set"] = {}
    for method in ALL_METHODS:
        for output in ["mae", "rmse", "runtime", "model_size"]:
            f = out_dir / "set" / f"{method}_{output}.parquet"
            if method.startswith("hgbr_def"):
                if not f.exists():
                    continue
                c = pd.read_parquet(f).merge(v2[["run_id", "set_id", output]], on="run_id")
                y, p = c[output].to_numpy(), c["pred"].to_numpy().astype(float)
                s = scores(y, p, c["set_id"].to_numpy(), best if output == "mae" else set())
            elif method == "hgbr_mono":
                ok = cv_mono[f"fold_{output}"] >= 0
                y, p = v2.loc[ok, output].to_numpy(), cv_mono.loc[ok, f"pred_{output}"].to_numpy().astype(float)
                s = scores(y, p, v2.loc[ok, "set_id"].to_numpy(), best if output == "mae" else set())
            else:
                a = acc.loc[(method, output)]
                s = {"mae": float(a["mae"]), "r2": float(a["r2"]), "n": int(a["n_runs"])}
                if output == "mae":
                    s["mae_best10"] = sel["criteria"][method]["2_heldout_best10pct"]
            res["set"][f"{method}_{output}"] = s

    # cluster split
    res["cluster"], bins_rows = {}, []
    edges = [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0]
    for method in ALL_METHODS:
        for output in ["mae", "rmse", "runtime", "model_size"]:
            f = out_dir / "cluster" / f"{method}_{output}.parquet"
            if not f.exists():
                continue
            c = pd.read_parquet(f).merge(v2[["run_id", "set_id", "train_frac", output]], on="run_id")
            y, p = c[output].to_numpy(), c["pred"].to_numpy().astype(float)
            s = scores(y, p, c["set_id"].to_numpy(), best if output == "mae" else set())
            for lo, hi in [(0.01, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.0)]:
                k = (c["train_frac"] >= lo) & (c["train_frac"] <= hi)
                s[f"mae_tf_{lo}_{hi}"] = mean_absolute_error(y[k], p[k])
            res["cluster"][f"{method}_{output}"] = s
            if output == "mae":  # error against distance to the nearest training set
                for split, c_ in [("cluster", c)] + ([("set", None)] if method == "hgbr_mono" else []):
                    if split == "set":
                        c_ = v2[["run_id", "set_id", "mae"]].assign(pred=cv_mono["pred_mae"].astype(float))
                    d = nn[split].loc[c_["set_id"]].to_numpy()
                    err = np.abs(c_["mae"].to_numpy() - c_["pred"].to_numpy())
                    for lo, hi in zip(edges[:-1], edges[1:]):
                        k = (d >= lo) & (d < hi)
                        if k.sum() >= 200:
                            bins_rows.append([method, split, lo, hi, float(np.median(d[k])), float(err[k].mean()), int(k.sum())])
    res["error_by_distance"] = bins_rows

    # buffers
    buf = [pd.read_csv(f) for f in sorted((out_dir / "buffer").glob("*.csv"))]
    if buf:
        b = pd.concat(buf)
        agg = b.groupby(["method", "kind", "radius"]).agg(
            mae=("mae", "mean"), mae_min=("mae", "min"), mae_max=("mae", "max"),
            best10=("mae_best10", "mean"), n_train_sets=("n_train_sets", "mean"), nn_median=("nn_median", "mean"),
        )  # fmt: skip
        res["buffer"] = [dict(zip(["method", "kind", "radius"], k)) | v for k, v in agg.to_dict("index").items()]

    # paired random sets, scored with the models fit on all runs
    res["paired"] = {}
    for method in ALL_METHODS:
        f = out_dir / "paired" / f"{method}.parquet"
        if not f.exists():
            continue
        p = pd.read_parquet(f).merge(runs[["run_id", "set_id", "fidelity", "mae", "rmse", "runtime", "model_size"]], on=["run_id", "set_id", "fidelity"])
        p = p[p["group"] == "random"]
        for output in ["mae", "rmse", "runtime", "model_size"]:
            y, q = p[output].to_numpy(), p[f"pred_{output}"].to_numpy()
            s = {"mae": mean_absolute_error(y, q), "r2": r2_score(y, q), "n": len(y)}
            for fid in ["1/9", "1/3", "1"]:
                k = (p["fidelity"] == fid).to_numpy()
                s[f"mae_{fid}"] = mean_absolute_error(y[k], q[k])
            if output != "model_size":  # criterion 3: set means at rank 0.5
                g = p.groupby(["set_id", "fidelity"]).agg(y=(output, "mean"), q=(f"pred_{output}_mid", "first"))
                s["set_mean_mae"] = mean_absolute_error(g["y"], g["q"])
            res["paired"][f"{method}_{output}"] = s
        if method == "hgbr_mono":
            err = (p["mae"] - p["pred_mae"]).abs().to_numpy()
            d = nn_paired.loc[pd.MultiIndex.from_frame(p[["set_id", "fidelity"]])].to_numpy()
            res["paired_points"] = {"nn_median": float(np.median(d)), "mae": float(err.mean())}

    # the ten candidates of the Space's search and the default settings, scored by cluster
    res["search"] = {f.stem: pd.read_csv(f).to_dict("records") for f in sorted((out_dir / "search").glob("*.csv"))}

    # the selection rule with criteria 1 and 2 from the cluster split (a later check)
    pf = REPO / "reports/crabnet_hyperparameter_immi/revision/paired_fidelity"
    checks = {}
    # the rule as applied (3,996 runs), after the runtime refit (4,252 runs), all 4,500 A100 runs
    for name, f in [("as_applied", "selection_result.json"), ("refit", "surrogate_comparison_4252.json"),
                    ("all_a100", "surrogate_comparison.json")]:  # fmt: skip
        crit = {m: dict(v) for m, v in json.loads((pf / f).read_text())["criteria"].items()}
        sums = {}
        for variant in ["set", "cluster"]:
            c2 = {m: dict(v) for m, v in crit.items()}
            if variant == "cluster" and all(f"{m}_mae" in res["cluster"] for m in c2):
                for m in c2:
                    c2[m]["1_heldout_all"] = res["cluster"][f"{m}_mae"]["mae"]
                    c2[m]["2_heldout_best10pct"] = res["cluster"][f"{m}_mae"]["mae_best10"]
            ranks = pd.DataFrame(c2).rank(axis=1, method="min")
            sums[variant] = {"rank_sum": ranks.sum().to_dict(), "ranks_1_2": ranks.iloc[:2].to_dict()}
        checks[name] = sums
    # all 4,500 A100 runs with the two default-settings models added (their criteria 3 to 7
    # from paired_fidelity.py surrogates, saved as selection_defaults.json)
    f = out_dir / "selection_defaults.json"
    if f.exists():
        crit = json.loads((pf / "surrogate_comparison.json").read_text())["criteria"] | json.loads(f.read_text())["criteria"]
        sums = {}
        for variant in ["set", "cluster"]:
            c2 = {m: dict(v) for m, v in crit.items()}
            for m in c2:
                c2[m]["1_heldout_all"] = res[variant][f"{m}_mae"]["mae"]
                c2[m]["2_heldout_best10pct"] = res[variant][f"{m}_mae"]["mae_best10"]
            ranks = pd.DataFrame(c2).rank(axis=1, method="min")
            sums[variant] = {"criteria": c2, "ranks": ranks.to_dict(), "rank_sum": ranks.sum().to_dict()}
        checks["all_a100_with_defaults"] = sums
    res["selection_check"] = checks
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ["nn", "set", "cluster", "paired", "selection_check"] if k in res}, indent=1, default=float))


if sys.argv[1] == "cluster":
    run_cluster(*sys.argv[2:5])
elif sys.argv[1] == "set":
    run_cluster(*sys.argv[2:5], split="set")
elif sys.argv[1] == "search":
    run_search(*sys.argv[2:4])
elif sys.argv[1] == "buffer":
    run_buffer(*sys.argv[2:4])
elif sys.argv[1] == "paired":
    run_paired(*sys.argv[2:5])
else:
    summary(*sys.argv[2:4])
