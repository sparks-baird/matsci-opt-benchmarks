"""Paired train_frac runs: how well cheap CrabNet runs predict full-fidelity results.

Each v2 hyperparameter set was trained at one train_frac, so the fidelity correlations
in the paper came from a surrogate. This design trains 500 sets at train_frac = 1/9,
1/3 and 1, three times each, with a new sample seed for every run, using the v2 code (a
new network per Matbench fold), environment and GPU type (A100). Groups:

- random: 250 sets drawn uniformly from the feasible space (get_parameters and its two
  constraints; integer hyperparameters rounded, choices equally likely)
- good_rf, good_hgbr: 125 sets each, drawn at random from the 2% of a pool of 200,000
  feasible sets with the lowest MAE predicted at train_frac = 1 (rank 0.5) by the v2
  random forest or the v2 gradient boosting surrogate. A set in both lists is drawn
  only once.

Modes::

    python paired_fidelity.py design SURROGATE_DIR RERUN_DIR
    python paired_fidelity.py collect RERUN_DIR OUT_DIR
    python paired_fidelity.py measure OUT_DIR
    python paired_fidelity.py surrogates OUT_DIR SETS_CSV V2_PARQUET NAME,MODEL_DIR,HELDOUT_PREFIX ...
    python paired_fidelity.py figure OUT_DIR FIGURE_STEM

``design`` writes RERUN_DIR/paired_fidelity/manifest.csv for ``rerun.py run --design
paired_fidelity``. Runs are grouped in units of one set and one repeat (its three
fidelities), and units are packed, longest first by the gradient boosting runtime
prediction, into array tasks of about --hours of A100 time, with the tasks of repeat 0
first. The same runs, one per task, also ran on CPU nodes (design paired_fidelity_cpu)
while the A100s were taken by their owners.

``collect`` merges the A100 and CPU results with the manifest: OUT_DIR/paired_runs.csv
has one result per run (the A100 one when both exist) and paired_runs_all.csv.gz every
result. ``measure`` uses the measured runs only: Spearman correlations between the set
means at each fidelity with bootstrap intervals, the ceiling that run-to-run noise puts
on them, informativeness as in Sabanza-Gil et al. (2025; R^2 of a linear fit of the
full-fidelity value on the low-fidelity value), overlap of the best sets, A100 cost
ratios and the CPU vs A100 check, in OUT_DIR/measured.json and set_means.csv.

``surrogates`` scores candidate surrogates by the rule in
``reports/crabnet_hyperparameter_immi/revision/paired_fidelity/selection_rule.md``.
MODEL_DIR holds mae.pkl and runtime.pkl; HELDOUT_PREFIX + ``mae_heldout.parquet`` holds
the held-out predictions of fit_surrogates_v2.py (or, with --heldout-json, criteria 1 and
2 come from an earlier surrogate_comparison.json). Writes OUT_DIR/surrogate_comparison.json
and surrogate_curves.csv (each candidate's Spearman correlation with train_frac = 1 over
the paired sets on a grid of train_frac, noise-free and with its rank noise averaged over
three draws, as for the measured set means). ``figure`` draws the measured set means,
the correlations against the surrogates' and the informativeness against the cost ratio
(FIGURE_STEM.pdf and .png).
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["design", "collect", "measure", "surrogates", "figure"])
parser.add_argument("paths", nargs="+", type=Path)
parser.add_argument("--hours", type=float, default=0.75)
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--boot", type=int, default=2000)
parser.add_argument("--chosen", help="figure: the surrogate the rule picked (default: surrogate_comparison.json)")
parser.add_argument("--heldout-json", type=Path, help="surrogates: take criteria 1 and 2 (held-out errors on the v2 runs, "
                    "which do not use the paired runs) from this earlier surrogate_comparison.json")  # fmt: skip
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



if args.mode == "design":
    surrogate_dir, rerun_dir = args.paths
    rng = np.random.default_rng(args.seed)
    random_sets = draw(rng, 250).assign(group="random")

    pool = draw(rng, 200_000)
    top = {}
    for name in ["rf", "hgbr"]:
        model = joblib.load(surrogate_dir / name / "mae.pkl")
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
        model = joblib.load(surrogate_dir / name / "mae.pkl")
        sets[f"pred_mae_{name}"] = model.predict(features(sets, 1.0, "mae_rank"))
        del model
    sets.insert(0, "set_id", np.arange(len(sets)))

    runs = sets.loc[sets.index.repeat(REPEATS * len(FIDELITIES))].reset_index(drop=True)
    runs["repeat"] = np.tile(np.repeat(np.arange(REPEATS), len(FIDELITIES)), len(sets))
    runs["train_frac"] = np.tile(FIDELITIES, REPEATS * len(sets))
    runs["fidelity"] = runs["train_frac"].map({1 / 9: "1/9", 1 / 3: "1/3", 1.0: "1"})
    # a new seed for every run (v1 and v2 used 0 to 999)
    runs["sample_seed"] = rng.choice(np.arange(1000, 1_000_000), len(runs), replace=False)
    runtime = joblib.load(surrogate_dir / "hgbr" / "runtime.pkl")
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

    out = rerun_dir / "paired_fidelity" / "manifest.csv"
    assert not (out.parent / "results").exists(), f"{out.parent} has results; leave them"
    out.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out, index=False)
    sets.to_csv(out.parent / "sets.csv", index=False)
    print(runs.groupby("group")["set_id"].nunique().to_dict())
    print(f"{len(runs)} runs, {runs['pred_runtime_hgbr'].sum() / 3600:.0f} predicted A100 hours")
    print(runs.groupby(["group", "fidelity"])["pred_runtime_hgbr"].median().round(0).unstack())
    print(f"{len(load)} tasks, predicted hours per task: median {np.median(load) / 3600:.2f}, max {load.max() / 3600:.2f}")
    print(sets.groupby("group")[["pred_mae_rf", "pred_mae_hgbr"]].median().round(3))

if args.mode == "collect":
    rerun_dir, out_dir = args.paths
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(rerun_dir / "paired_fidelity" / "manifest.csv")
    records = []
    for design, source in [("paired_fidelity", "a100"), ("paired_fidelity_cpu", "cpu")]:
        for path in sorted((rerun_dir / design / "results").glob("task_*.jsonl")):
            for line in path.open():
                try:  # a task killed mid-write can leave a partial line
                    records.append(json.loads(line) | {"source": source})
                except json.JSONDecodeError:
                    pass
    res = pd.json_normalize(records)
    res = res.rename(columns={"scores.mae.mean": "mae", "scores.rmse.mean": "rmse"})
    if "error" not in res:
        res["error"] = np.nan
    folds = [f"fold_scores.fold_{i}.mae" for i in range(5)]
    keep = ["run_id", "source", "gpu", "host", "threads", "finished", "error", "mae", "rmse",
            "runtime", "model_size", *folds]  # fmt: skip
    cols = ["run_id", "set_id", "group", "repeat", "fidelity", "train_frac", "sample_seed",
            "pred_mae_rf", "pred_mae_hgbr", "pred_runtime_hgbr"]  # fmt: skip
    every = manifest[cols].merge(res.reindex(columns=keep), on="run_id")
    every.to_csv(out_dir / "paired_runs_all.csv.gz", index=False)
    ok = every[every["error"].isna() & every["mae"].notna()]
    one = ok.assign(cpu=ok["source"] == "cpu").sort_values(["run_id", "cpu", "finished"])
    one = one.drop_duplicates("run_id").drop(columns="cpu")
    one.to_csv(out_dir / "paired_runs.csv", index=False)
    print(f"{len(every)} results ({every['error'].notna().sum()} failed); {len(one)} of {len(manifest)} runs")
    print(one.groupby(["group", "fidelity"])["source"].value_counts().unstack().fillna(0).astype(int))

if args.mode == "measure":
    from scipy.stats import pearsonr, spearmanr

    out_dir = args.paths[0]
    runs = pd.read_csv(out_dir / "paired_runs.csv")
    FID = ["1/9", "1/3", "1"]
    fi = np.abs(np.log(runs["train_frac"].to_numpy())[:, None] - np.log([1 / 9, 1 / 3, 1])).argmin(axis=1)
    runs["fidelity"] = np.array(FID)[fi]
    sets = pd.read_csv(out_dir / "paired_runs_all.csv.gz", usecols=["set_id", "group", "pred_mae_rf", "pred_mae_hgbr"])
    sets = sets.drop_duplicates("set_id").set_index("set_id").sort_index()
    # MAE of each run as set x repeat x fidelity
    V = np.full((sets.index.max() + 1, 3, 3), np.nan)
    V[runs["set_id"].to_numpy(), runs["repeat"].to_numpy(), fi] = runs["mae"].to_numpy()
    n = np.isfinite(V).sum(axis=1)  # repeats per set and fidelity
    with np.errstate(invalid="ignore"):
        M = np.nanmean(V, axis=1)  # set means per fidelity
    complete = (n > 0).all(axis=1)
    table = sets.assign(**{f"mae_{f}": M[sets.index, i] for i, f in enumerate(FID)})
    table = table.assign(**{f"n_{f}": n[sets.index, i] for i, f in enumerate(FID)})
    table.to_csv(out_dir / "set_means.csv")

    def spear(a, b):
        ok = np.isfinite(a) & np.isfinite(b)
        return spearmanr(a[ok], b[ok])[0] if ok.sum() > 3 else np.nan

    def retest(idx, i):
        # single-run Spearman between two repeats of the same sets at fidelity i
        return np.nanmean([spear(V[idx, a, i], V[idx, b, i]) for a, b in [(0, 1), (0, 2), (1, 2)]])

    def stats(idx):
        out = {}
        k10 = max(1, int(round(0.1 * len(idx))))
        # positions, not set ids, so that a set drawn twice by the bootstrap counts twice
        best_full = set(np.argsort(M[idx, 2], kind="stable")[:k10])
        for i, f in [(0, "1/9"), (1, "1/3")]:
            rho = spear(M[idx, i], M[idx, 2])
            r1, rf = retest(idx, i), retest(idx, 2)
            kf, k1 = n[idx, i].mean(), n[idx, 2].mean()
            rel = [k * r / (1 + (k - 1) * r) for k, r in [(kf, r1), (k1, rf)]]
            ceiling = float(np.sqrt(rel[0] * rel[1]))
            top_f = np.argsort(M[idx, i], kind="stable")
            out[f] = {
                "spearman": rho,
                "noise_ceiling": ceiling,
                "spearman_over_ceiling": rho / ceiling,
                "r2_linear": pearsonr(M[idx, i], M[idx, 2])[0] ** 2,
                "single_run_retest_spearman": r1,
                "single_run_retest_spearman_full": rf,
                "single_run_spearman": np.nanmean([spear(V[idx, r, i], M[idx, 2]) for r in range(REPEATS)]),
                "best10pct_overlap": len(best_full & set(top_f[:k10])) / k10,
                "best10pct_kept_in_best_third": len(best_full & set(top_f[: int(np.ceil(len(idx) / 3))])) / k10,
            }
        out["1/9 vs 1/3"] = {"spearman": spear(M[idx, 0], M[idx, 1])}
        return out

    def flat(d, prefix=""):
        return {f"{prefix}{k}|{kk}": v for k, sub in d.items() for kk, v in sub.items()}

    rng = np.random.default_rng(0)
    groups = {"random": ["random"], "good": ["good_rf", "good_hgbr"], "good_rf": ["good_rf"], "good_hgbr": ["good_hgbr"]}
    result = {"n_runs": len(runs), "runs_by_source": runs["source"].value_counts().to_dict(), "groups": {}}
    for name, members in groups.items():
        idx = np.array([s for s in sets.index[sets["group"].isin(members)] if complete[s]], dtype=int)
        if len(idx) < 5:
            continue
        point = stats(idx)
        boot = pd.DataFrame([flat(stats(rng.choice(idx, len(idx)))) for _ in range(args.boot)])
        ci = {c: [float(boot[c].quantile(0.025)), float(boot[c].quantile(0.975))] for c in boot}
        for c, v in flat(point).items():
            f, key = c.split("|")
            point[f][key] = {"value": float(v), "ci95": ci[c]}
        median_mae = {f: float(np.median(M[idx, i])) for i, f in enumerate(FID)}
        repeats = {f: int(n[idx, i].sum()) for i, f in enumerate(FID)}
        sd = {f: float(np.nanmedian(np.nanstd(V[idx][n[idx, i] >= 2, :, i], axis=1, ddof=1))) for i, f in enumerate(FID)}
        result["groups"][name] = point | {
            "n_sets": len(idx), "runs": repeats, "median_mae_eV": median_mae, "median_within_set_sd_eV": sd,
        }  # fmt: skip

    # best tenth of the random sets, chosen by repeat 0 at train_frac = 1 and measured on
    # repeats 1 and 2, so that the noise in the selection does not enter the correlation
    idx = np.array([s for s in sets.index[sets["group"] == "random"] if complete[s] and np.isfinite(V[s, 0, 2])], dtype=int)
    best = idx[np.argsort(V[idx, 0, 2])[: max(1, int(round(0.1 * len(idx))))]]
    with np.errstate(invalid="ignore"):
        later = np.nanmean(V[:, 1:, :], axis=1)
    best = best[np.isfinite(later[best]).all(axis=1)]
    sub = {}
    for i, f in [(0, "1/9"), (1, "1/3")] if len(best) > 3 else []:
        vals = [spear(later[b, i], later[b, 2]) for b in (rng.choice(best, len(best)) for _ in range(args.boot))]
        sub[f] = {"spearman": spear(later[best, i], later[best, 2]), "ci95": np.nanpercentile(vals, [2.5, 97.5]).tolist()}
    result["random_best_tenth_by_repeat0"] = {"n_sets": len(best), **sub}

    # A100 cost: runtime at 1/9 and 1/3 over runtime at 1 for the same set and repeat,
    # all three on the A100 (one task, so one GPU)
    a100 = runs[runs["source"] == "a100"].pivot_table(index=["group", "set_id", "repeat"], columns="fidelity", values="runtime")
    a100 = a100.reindex(columns=FID).dropna()
    cost = {}
    for name, members in groups.items():
        g = a100[a100.index.get_level_values("group").isin(members)]
        cost[name] = {"n_units": len(g)}
        for f in ["1/9", "1/3"]:
            r = g[f] / g["1"]
            cost[name][f] = {
                "median_ratio": float(r.median()), "iqr": r.quantile([0.25, 0.75]).tolist(),
                "total_ratio": float(g[f].sum() / g["1"].sum()),
            }  # fmt: skip
        cost[name]["median_runtime_s"] = g.median().to_dict()
    result["a100_cost"] = cost

    # CPU vs A100 for runs done on both, against the difference of two repeats
    every = pd.read_csv(out_dir / "paired_runs_all.csv.gz")
    every = every[every["error"].isna() & every["mae"].notna()]
    both = every.pivot_table(index="run_id", columns="source", values="mae")
    both = both.reindex(columns=["a100", "cpu"]).dropna()
    d = both["cpu"] - both["a100"]
    rep = np.diff(V[:, :2, :], axis=1).ravel()
    rep = rep[np.isfinite(rep)]
    result["cpu_vs_a100"] = {
        "n_runs": len(d), "mean_diff_eV": float(d.mean()), "se_eV": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
        "sd_diff_eV": float(d.std(ddof=1)) if len(d) > 1 else None,
        "sd_diff_two_repeats_eV": float(np.std(rep, ddof=1)) if len(rep) > 1 else None,
        "spearman": spear(both["cpu"].to_numpy(), both["a100"].to_numpy()) if len(d) > 3 else None,
    }  # fmt: skip
    (out_dir / "measured.json").write_text(json.dumps(result, indent=1, default=float))
    for name, g in result["groups"].items():
        print(name, g["n_sets"], "sets;", {f: round(g[f]["spearman"]["value"], 3) for f in ["1/9", "1/3"]},
              "ceiling", {f: round(g[f]["noise_ceiling"]["value"], 3) for f in ["1/9", "1/3"]},
              "R2", {f: round(g[f]["r2_linear"]["value"], 3) for f in ["1/9", "1/3"]})  # fmt: skip
    print("cost", {k: {f: round(v[f]["median_ratio"], 3) for f in ["1/9", "1/3"]} | {"n": v["n_units"]} for k, v in cost.items()})
    print("cpu vs a100", result["cpu_vs_a100"])

if args.mode == "surrogates":
    from scipy.stats import spearmanr

    out_dir, sets_csv, v2_parquet, *specs = args.paths
    TF = [1 / 9, 1 / 3, 1.0]
    runs = pd.read_csv(out_dir / "paired_runs.csv")
    fi = np.abs(np.log(runs["train_frac"].to_numpy())[:, None] - np.log(TF)).argmin(axis=1)
    sets = pd.read_csv(sets_csv).set_index("set_id").sort_index()
    S = sets.index.max() + 1
    V = np.full((S, 3, 3), np.nan)  # measured MAE, set x repeat x fidelity
    V[runs["set_id"].to_numpy(), runs["repeat"].to_numpy(), fi] = runs["mae"].to_numpy()
    n = np.isfinite(V).sum(axis=1)
    with np.errstate(invalid="ignore"):
        M = np.nanmean(V, axis=1)
    group = sets["group"].reindex(range(S)).to_numpy()
    complete = (n > 0).all(axis=1)
    members = {"random": group == "random", "good": np.char.startswith(group.astype(str), "good")}
    a100 = runs[runs["source"] == "a100"].reset_index(drop=True)
    v2 = pd.read_parquet(v2_parquet, columns=["run_id", "set_id", "mae"])
    set_mae = v2.groupby("set_id")["mae"].mean()
    best_runs = v2.loc[v2["set_id"].isin(set_mae.index[set_mae <= set_mae.quantile(0.1)]), "run_id"]

    def spear(a, b):
        return spearmanr(a, b)[0]

    def rows_for(idx_s, tf, rank):
        return features(sets.loc[idx_s].reset_index(drop=True), tf, rank)

    n_sim = 50
    s_, r_, f_ = np.nonzero(np.isfinite(V))  # the measured runs
    U = np.random.default_rng(1).uniform(size=(n_sim, len(s_)))  # same draws for all
    grid = [0.05, 0.1, 1 / 9, 0.2, 0.3, 1 / 3, 0.5, 0.75, 1.0]
    crit, extra, curves = {}, {}, []
    for spec in specs:
        name, model_dir, heldout = str(spec).split(",")
        mae_model = joblib.load(Path(model_dir) / "mae.pkl")
        rt_model = joblib.load(Path(model_dir) / "runtime.pkl")
        for m in (mae_model, rt_model):
            if hasattr(m, "n_jobs"):
                m.n_jobs = -1
        P = {tf: mae_model.predict(rows_for(sets.index, tf, "mae_rank")) for tf in grid}
        P = {tf: pd.Series(v, sets.index).reindex(range(S)).to_numpy() for tf, v in P.items()}
        X = rows_for(s_, np.array(TF)[f_], "mae_rank")
        X = pd.concat([X] * n_sim, ignore_index=True).assign(mae_rank=U.ravel())
        sim = np.full((n_sim, S, 3, 3), np.nan)
        sim[:, s_, r_, f_] = mae_model.predict(X).reshape(n_sim, -1)
        with np.errstate(invalid="ignore"):
            simM = np.nanmean(sim, axis=2)
        rho, noise = {}, {}
        for g, mask in members.items():
            idx = np.nonzero(mask & complete)[0]
            for i, f in [(0, "1/9"), (1, "1/3")]:
                rho[f"{g} {f}"] = {
                    "measured": spear(M[idx, i], M[idx, 2]),
                    "surrogate_simulated": float(np.mean([spear(simM[k, idx, i], simM[k, idx, 2]) for k in range(n_sim)])),
                    "surrogate_noise_free": spear(P[TF[i]][idx], P[1.0][idx]),
                }  # fmt: skip
            for i, f in enumerate(["1/9", "1/3", "1"]):
                two = np.nonzero(mask & (n[:, i] >= 2))[0]
                if len(two) < 5:
                    continue
                with np.errstate(invalid="ignore"):
                    meas = np.nanmedian(np.nanstd(V[two, :, i], axis=1, ddof=1))
                    sur = np.mean([np.nanmedian(np.nanstd(sim[k][two, :, i], axis=1, ddof=1)) for k in range(n_sim)])
                noise[f"{g} {f}"] = {"measured_eV": float(meas), "surrogate_eV": float(sur)}
        err = {g: np.abs(np.stack([P[tf] for tf in TF], axis=1) - M)[members_g] for g, members_g in [
            ("random", group == "random"), ("good_other", group == ("good_hgbr" if name == "rf" else "good_rf"))]}  # fmt: skip
        rt_pred = rt_model.predict(rows_for(a100["set_id"], a100["train_frac"].to_numpy(), "runtime_rank"))
        if args.heldout_json:
            h1, h2 = (json.loads(args.heldout_json.read_text())["criteria"][name][k] for k in ["1_heldout_all", "2_heldout_best10pct"])
        else:
            held = pd.read_parquet(f"{heldout}mae_heldout.parquet")
            h1 = float((held["y_pred"] - held["y_true"]).abs().mean())
            h2 = float((held["y_pred"] - held["y_true"]).abs()[held["run_id"].isin(best_runs)].mean())
        crit[name] = {
            "1_heldout_all": h1,
            "2_heldout_best10pct": h2,
            "3_paired_values_random": float(np.nanmean(err["random"])),
            "4_paired_values_good_not_own": float(np.nanmean(err["good_other"])),
            "5_rankings_across_fidelities": float(np.mean([abs(v["surrogate_simulated"] - v["measured"]) for v in rho.values()])),
            "6_runtime_log10": float(np.mean(np.abs(np.log10(np.clip(rt_pred, 1.0, None)) - np.log10(a100["runtime"])))),
            "7_noise_log_ratio": float(np.mean([abs(np.log(v["surrogate_eV"] / v["measured_eV"])) for v in noise.values()])) if noise else np.nan,
        }  # fmt: skip
        rt = {tf: rt_model.predict(rows_for(sets.index, tf, "runtime_rank")) for tf in TF}
        extra[name] = {
            "spearman": rho, "noise": noise,
            "runtime_ratio_median": {f: float(np.median(rt[tf] / np.clip(rt[1.0], 1e-9, None))) for f, tf in [("1/9", TF[0]), ("1/3", TF[1])]},
            "n_a100_runs": len(a100),
        }  # fmt: skip
        # the same with the surrogate's noise, like the measured correlations: means of
        # three rank draws per set at train_frac and three independent draws at 1
        G = np.random.default_rng(2)
        X0 = rows_for(sets.index, 1.0, "mae_rank")

        def noisy(tf):
            X = pd.concat([X0.assign(train_frac=tf)] * (n_sim * 3), ignore_index=True).assign(mae_rank=G.uniform(size=len(X0) * n_sim * 3))
            p = mae_model.predict(X).reshape(n_sim, 3, len(sets)).mean(axis=1)
            return pd.DataFrame(p, columns=sets.index).reindex(columns=range(S)).to_numpy()

        ref, Q = noisy(1.0), {tf: noisy(tf) for tf in grid}
        for g, mask in members.items():
            idx = np.nonzero(mask & complete)[0]
            curves += [{"surrogate": name, "group": g, "train_frac": tf, "spearman": spear(P[tf][idx], P[1.0][idx]),
                        "spearman_noisy": float(np.mean([spear(Q[tf][k, idx], ref[k, idx]) for k in range(n_sim)]))} for tf in grid]  # fmt: skip
        print(name, {k: round(v, 4) for k, v in crit[name].items()}, flush=True)
        del mae_model, rt_model

    table = pd.DataFrame(crit).T
    ranks = table.rank(axis=0, method="average")
    total = ranks.sum(axis=1)
    low = total.min()
    if "hgbr" in total and total["hgbr"] <= low + 1:
        chosen = "hgbr"
    else:
        tied = [c for c in ["rf", "hgbr_mono", *total.index] if c in total and total[c] == low]
        chosen = tied[0]
    result = {"criteria": crit, "ranks": ranks.to_dict(orient="index"), "rank_sum": total.to_dict(), "chosen": chosen, "details": extra}
    result["n_sets_complete"] = {g: int((mask & complete).sum()) for g, mask in members.items()}
    (out_dir / "surrogate_comparison.json").write_text(json.dumps(result, indent=1, default=float))
    pd.DataFrame(curves).to_csv(out_dir / "surrogate_curves.csv", index=False)
    print(table.round(4).to_string())
    print("rank sums:", total.to_dict(), "-> chosen:", chosen)
    for name, d in extra.items():
        print(name, {k: (round(v["measured"], 3), round(v["surrogate_simulated"], 3), round(v["surrogate_noise_free"], 3)) for k, v in d["spearman"].items()})

if args.mode == "figure":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir, stem = args.paths
    m = json.loads((out_dir / "measured.json").read_text())
    curves = pd.read_csv(out_dir / "surrogate_curves.csv")
    chosen = args.chosen or json.loads((out_dir / "surrogate_comparison.json").read_text())["chosen"]
    other = "rf" if chosen != "rf" else "hgbr"
    t = pd.read_csv(out_dir / "set_means.csv").dropna(subset=["mae_1/9", "mae_1/3", "mae_1"])
    t["g"] = np.where(t["group"] == "random", "random", "good")
    color = {"random": "#257de0", "good": "#ec4647"}
    name = {"random": "random sets", "good": "good sets"}
    model = {"rf": "random forest", "hgbr": "gradient boosting", "hgbr_mono": "monotone gradient boosting"}
    # drawn at the text width of the journal template (372 pt), so it prints at 100% scale
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    plt.rcParams.update({"axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
    marker = {"random": "o", "good": "s"}
    fig, ax = plt.subplots(2, 2, figsize=(372 / 72.27, 5.0), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.06, hspace=0.06)
    ax[0, 1].sharey(ax[0, 0])
    for a, f in [(ax[0, 0], "1/9"), (ax[0, 1], "1/3")]:
        for g in ["random", "good"]:
            d = t[t["g"] == g]
            v = m["groups"][g][f]["spearman"]
            lab = f"{g}: $\\rho$ = {v['value']:.2f} ({v['ci95'][0]:.2f} to {v['ci95'][1]:.2f})"
            a.plot(d[f"mae_{f}"], d["mae_1"], marker[g], ms=2.2, alpha=0.6, mec="none", color=color[g], label=lab)
        a.set(xlabel=f"MAE at train_frac = {f} (eV)")
        a.legend(frameon=False, loc="upper left", handletextpad=0.2, handlelength=1.0, labelspacing=0.3,
                 markerscale=1.6, borderaxespad=0.2)
    ax[0, 0].set_ylabel("MAE at train_frac = 1 (eV)")
    ax[0, 1].tick_params(labelleft=False)
    lo, hi = ax[0, 0].get_ylim()
    ax[0, 0].set_ylim(lo, hi + 0.2 * (hi - lo))  # room for the legend above the points
    a = ax[1, 0]
    for g in ["random", "good"]:
        for s, ls in [(chosen, "-"), (other, "--")]:
            c = curves[(curves["surrogate"] == s) & (curves["group"] == g)]
            a.plot(c["train_frac"], c["spearman_noisy"], ls, color=color[g], lw=1.0)
        for f, x in [("1/9", 1 / 9), ("1/3", 1 / 3)]:
            v = m["groups"][g][f]["spearman"]
            err = [[v["value"] - v["ci95"][0]], [v["ci95"][1] - v["value"]]]
            a.errorbar(x, v["value"], yerr=err, fmt=marker[g], color=color[g], ms=4, mec="white", mew=0.6, capsize=2, lw=1)
            a.plot(x, m["groups"][g][f]["noise_ceiling"]["value"], "_", color=color[g], ms=8, mew=1.2)
    # the two groups are labeled directly, the line styles in the legend below the panels
    a.text(0.05, 0.9, "random", color=color["random"], fontsize=7.5, va="bottom")
    a.text(0.05, 0.25, "good", color=color["good"], fontsize=7.5, va="center")
    a.set_xscale("log")
    a.set_xticks([0.05, 1 / 9, 0.2, 1 / 3, 0.5, 1], ["0.05", "1/9", "0.2", "1/3", "0.5", "1"])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set(xlabel="train_frac", ylabel="Spearman $\\rho$ with train_frac = 1", ylim=(min(0.0, curves["spearman_noisy"].min() - 0.05), 1.02), xlim=(0.045, 1.05))
    a = ax[1, 1]
    # region where Sabanza-Gil et al. found multi-fidelity BO to pay off, labeled above it
    a.add_patch(plt.Rectangle((0, 0.8), 0.1, 0.2, color="#e8e8e8", lw=0))
    a.text(0.003, 1.015, "favorable for multi-fidelity BO\n(Sabanza-Gil et al.)", va="bottom", fontsize=7.5, color="#555555", linespacing=1.1)
    for g in ["random", "good"]:
        for f in ["1/9", "1/3"]:
            c, r2 = m["a100_cost"][g][f], m["groups"][g][f]["r2_linear"]
            xerr = [[c["median_ratio"] - c["iqr"][0]], [c["iqr"][1] - c["median_ratio"]]]
            yerr = [[r2["value"] - r2["ci95"][0]], [r2["ci95"][1] - r2["value"]]]
            a.errorbar(c["median_ratio"], r2["value"], xerr=xerr, yerr=yerr, fmt=marker[g], color=color[g], ms=4, mec="white", mew=0.6, capsize=2, lw=1)
            a.annotate(f"{f}", (c["median_ratio"], r2["value"]), xytext=(5, 2), textcoords="offset points", fontsize=7.5, color="#191919")
    a.set(xlim=(0, 0.6), ylim=(0, 1.2), yticks=np.arange(0, 1.01, 0.2), xlabel="cost ratio", ylabel="informativeness (R\u00b2)")
    a.spines["left"].set_bounds(0, 1)
    handles = [plt.Line2D([], [], ls="none", marker=marker[g], color=color[g], ms=4, label=name[g]) for g in ["random", "good"]]
    handles += [plt.Line2D([], [], ls="none", marker="o", color="#666666", ms=4, label="measured (95% interval)")]
    handles += [plt.Line2D([], [], ls=ls, color="#666666", lw=1, label=f"surrogate: {model[s]}") for s, ls in [(chosen, "-"), (other, "--")]]
    handles += [plt.Line2D([], [], ls="none", marker="_", color="#666666", ms=8, mew=1.2, label="ceiling set by run-to-run noise")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=7.5, handlelength=1.8, columnspacing=2.0)
    for a, letter in zip(ax.ravel(), "abcd"):
        a.set_title(f"({letter})", loc="left", fontweight="bold", fontsize=8, pad=3)
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=300)
    print("figure", stem)
