"""Compare eight optimizers on CrabNet v2, particle packing and Olympus benchmarks.

Every campaign is a single-objective run of 50 evaluations (10 initial points for the
model-based methods), once with the benchmark's own noise model and once without.
Each evaluation logs the value the optimizer saw and the noise-free value, and
campaigns are scored by the noise-free value. Seeds 0 to 19 are shared by all methods,
benchmarks and noise settings. ``optimizer_benchmark_orc.sh`` runs it on BYU ORC.

Benchmarks (``BENCHMARKS``):

- ``crabnet``: CrabNet v2 surrogate MAE (minimize; the random forest refit on the v2
  data, ``surrogates_v2/rf/mae.pkl``, published as key ``mae`` of ``surrogate_models.pkl``
  in the version 2 Zenodo record, 10.5281/zenodo.25814761, or the gradient boosting model
  of the same record, ``surrogates_v2/hgbr/mae.pkl``; whichever ``export`` wrote to
  BENCH_DIR/forests/crabnet) at train_frac = 1 over 20 numeric
  and 3 categorical hyperparameters with betas1 <= betas2 and
  emb_scaler + pos_scaler <= 1. Noise ``rank``: mae_rank ~ U(0, 1) (the deposited
  repeats); ``gauss``: constant Gaussian with the same root-mean-square deviation from
  the noise-free value (rank 0.5). Integer hyperparameters are searched as continuous
  values and rounded before evaluation.
- ``particle_packing``: FBA packing fraction (maximize) from the Zenodo 7696165
  surrogate at 1,000 particles and safety factor 2.0. Three log-normal modes with
  mu in [1, 5] and sigma in [0.1, 1], sigma1 <= sigma2 <= sigma3 as in the dataset,
  and comp3 = 1 - comp1 - comp2 as in the module (``comp1 + comp2 <= 1``). Noise
  ``rank``: fba_rank ~ U(0, 1).
- Olympus emulators ``fullerenes``, ``suzuki_i`` (yield), ``hplc`` and
  ``oer_plate_3496`` (la_load = 1 - the other five loads). Noise ``bnn``: one draw of
  the Bayesian neural network weights (Olympus's default output); noise-free: the
  mean of 100 draws. Evaluated by ``olympus_bridge.py`` in its own container.
- Olympus test functions ``branin`` (2-D), ``levy`` (6-D), ``styblinski_tang`` (23-D)
  on [0, 1]^d. Noise ``gauss``: Olympus GaussianNoise with a scale of 10% of the
  function's standard deviation over uniform random inputs.

Methods: random, grid, sobol, lhs, ga (pymoo), ax (Ax default BoTorch generator),
ax_saasbo (Ax with a SAAS fully Bayesian GP), bofire (SoboStrategy), all with the
libraries' default settings. Random, Sobol, Latin hypercube and grid designs reject
infeasible points; the GA repairs them; Ax and BoFire use the constraints natively.

Two more tests on CrabNet v2 (``MFMO``, own methods, 20 seeds, rank noise on both
surrogates: mae_rank and runtime_rank ~ U(0, 1), drawn independently per evaluation):

- ``crabnet_mf`` (multi-fidelity): the same search space with train_frac in {1/9, 1/3, 1}.
  An evaluation costs the noise-free A100 runtime of the v2 runtime surrogate at
  (x, train_frac); a campaign runs until its cumulative cost reaches
  B = 50 x the median runtime at train_frac = 1 over 4,000 feasible random sets
  (``budget.json``). Methods: random and bofire (SoboStrategy) at train_frac = 1,
  bofire_mf (MultiFidelityVarianceBasedStrategy, MultiTaskGP), hyperband (Optuna
  RandomSampler with HyperbandPruner, steps 1, 3, 9 = train_frac 1/9, 1/3, 1) and
  tpe_hyperband (the same with TPESampler, a Bayesian method in the style of BOHB), and
  screen (two stages: random sets at train_frac = 1/9 for half the budget, then those
  sets at 1 in order of their observed MAE at 1/9).
- ``crabnet_mo`` (multi-objective): MAE and log10 A100 runtime at train_frac = 1, both
  minimized, 50 evaluations. Methods: random, sobol, nsga2 (pymoo), bofire_mobo
  (MoboStrategy).

Usage (from the repository root, ``BENCH_DIR`` holds forests, manifest and results)::

    python optimizer_benchmark.py export PKL KEY FOREST_DIR   # sklearn trees -> .npy
    python optimizer_benchmark.py campaign BENCH NOISE METHOD SEED OUT.jsonl
    python optimizer_benchmark.py worker TASK_ID              # one Slurm array task
    python optimizer_benchmark.py manifest PHASE              # timing | full | crabnet
    python optimizer_benchmark.py timing                      # seconds per campaign
    python optimizer_benchmark.py todo                        # tasks with work left
    python optimizer_benchmark.py status
    python optimizer_benchmark.py collect OUT_DIR             # tables and figures
    python optimizer_benchmark.py manifest mfmo_timing        # or mfmo_full (MFMO tests)
    python optimizer_benchmark.py collect_mfmo OUT_DIR        # MFMO tables and figure
    python optimizer_benchmark.py importance OUT_DIR          # inputs behind the MAE variance
    python optimizer_benchmark.py fidelity_agreement OUT_DIR  # ranking at train_frac 1/9, 1/3
    python optimizer_benchmark.py plot RESULTS_DIR FIG_DIR    # figures from committed results
"""

import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

N_EVAL, N_INIT, N_SEEDS = 50, 10, 20
METHODS = ["random", "grid", "sobol", "lhs", "ga", "ax", "ax_saasbo", "bofire"]
MODEL_BASED = ["ax", "ax_saasbo", "bofire"]
BENCH_DIR = Path(os.environ.get("BENCH_DIR", "."))
TIME_LIMIT = float(os.environ.get("TIME_LIMIT_S", "3300"))  # stop before Slurm does
T_START = time.time()

# bounds from matsci_opt_benchmarks.crabnet_hyperparameter.utils.parameters
CRABNET = {
    "N": (1, 10),
    "alpha": (0.0, 1.0),
    "d_model": (100, 1024),
    "dim_feedforward": (1024, 4096),
    "dropout": (0.0, 1.0),
    "emb_scaler": (0.0, 1.0),
    "eps": (1e-7, 1e-4),
    "epochs_step": (5, 20),
    "fudge": (0.0, 0.1),
    "heads": (1, 10),
    "k": (2, 10),
    "lr": (1e-4, 6e-3),
    "pe_resolution": (2500, 10000),
    "ple_resolution": (2500, 10000),
    "pos_scaler": (0.0, 1.0),
    "weight_decay": (0.0, 1.0),
    "batch_size": (32, 256),
    "out_hidden4": (32, 512),
    "betas1": (0.5, 0.9999),
    "betas2": (0.5, 0.9999),
}
CRABNET_INTEGER = {"N", "d_model", "dim_feedforward", "epochs_step", "heads", "k"}
CRABNET_INTEGER |= {"pe_resolution", "ple_resolution", "batch_size", "out_hidden4"}
UNIT = (0.0, 1.0)
OER = ["ni_load", "fe_load", "co_load", "mn_load", "ce_load"]
BENCHMARKS = {
    "crabnet": {
        "floats": CRABNET,
        "choices": {
            "bias": ["False", "True"],
            "criterion": ["RobustL1", "RobustL2"],
            "elem_prop": ["mat2vec", "magpie", "onehot"],
        },
        "constraints": ["betas1 <= betas2", "emb_scaler + pos_scaler <= 1.0"],
        "minimize": True,
        "noise": ["none", "rank", "gauss"],
    },
    "particle_packing": {
        "floats": {f"mu{i}": (1.0, 5.0) for i in (1, 2, 3)}
        | {f"std{i}": (0.1, 1.0) for i in (1, 2, 3)}
        | {"comp1": UNIT, "comp2": UNIT},
        "constraints": ["std1 <= std2", "std2 <= std3", "comp1 + comp2 <= 1.0"],
        "minimize": False,
        "noise": ["none", "rank"],
    },
    "fullerenes": {
        "floats": {"reaction_time": (3.0, 31.0), "sultine": (1.5, 6.0), "temperature": (100.0, 150.0)},
        "minimize": False,
        "noise": ["none", "bnn"],
    },
    "suzuki_i": {
        "floats": {"res_time": (60.0, 600.0), "temperature": (30.0, 110.0), "catalyst_loading": (0.498, 2.515)},
        "choices": {"ligand": [f"L{i}" for i in range(8)]},
        "order": ["ligand", "res_time", "temperature", "catalyst_loading"],
        "minimize": False,
        "noise": ["none", "bnn"],
    },
    "hplc": {
        "floats": {
            "sample_loop": (0.0, 0.08),
            "additional_volume": (0.0, 0.06),
            "tubing_volume": (0.1, 0.9),
            "sample_flow": (0.5, 2.5),
            "push_speed": (80.0, 150.0),
            "wait_time": (0.5, 10.0),
        },
        "minimize": False,
        "noise": ["none", "bnn"],
    },
    "oer_plate_3496": {
        "floats": {k: UNIT for k in OER},
        "constraints": [" + ".join(OER) + " <= 1.0"],
        "order": OER + ["la_load"],
        "minimize": True,
        "noise": ["none", "bnn"],
    },
    "branin": {"floats": {f"x{i}": UNIT for i in range(2)}, "minimize": True, "noise": ["none", "gauss"]},
    "levy": {"floats": {f"x{i}": UNIT for i in range(6)}, "minimize": True, "noise": ["none", "gauss"]},
    "styblinski_tang": {"floats": {f"x{i}": UNIT for i in range(23)}, "minimize": True, "noise": ["none", "gauss"]},
}
FORESTS = {"crabnet", "particle_packing"}
MFMO = {
    "crabnet_mf": ["random", "bofire", "bofire_mf", "hyperband", "tpe_hyperband", "screen"],
    "crabnet_mo": ["random", "sobol", "nsga2", "bofire_mobo"],
}
MFMO_MODEL_BASED = ["bofire", "bofire_mf", "bofire_mobo"]  # resumed from their logs
FIDELITY = {"1": 1.0, "1/3": 1 / 3, "1/9": 1 / 9}  # train_frac; BoFire fidelities 0, 1, 2
MF_BUDGET_SCALE = float(os.environ.get("MF_BUDGET_SCALE", "1"))  # below 1 for smoke tests only
N_EVAL_MO = int(os.environ.get("N_EVAL_MO", str(N_EVAL)))  # fewer for smoke tests only
for name, b in BENCHMARKS.items():
    b.setdefault("choices", {})
    b.setdefault("constraints", [])
    b["names"] = list(b["floats"]) + list(b["choices"])
    b.setdefault("order", b["names"])
    b["dim"] = len(b["names"])
    # "a <= b" or "a + b + ... <= c" as (coefficients, rhs) for sum(coef * x) <= rhs
    b["linear"] = []
    for c in b["constraints"]:
        lhs, rhs = (s.strip() for s in c.split("<="))
        coef = {k.strip(): 1.0 for k in lhs.split("+")}
        try:
            b["linear"].append((coef, float(rhs)))
        except ValueError:
            b["linear"].append((coef | {rhs: -1.0}, 0.0))
ARRAYS = ["children_left", "children_right", "feature", "threshold", "value", "roots"]
mode = sys.argv[1]


def load_forest(forest_dir):
    forest = {k: np.load(Path(forest_dir) / f"{k}.npy", mmap_mode="r") for k in ARRAYS}
    forest["log"] = (Path(forest_dir) / "log_target").exists()  # trees predict log runtime
    return forest


def predict(forest, X):
    """Mean over trees; sklearn compares float32 inputs against thresholds."""
    X = np.asarray(X, dtype=np.float32).astype(np.float64)
    node = np.repeat(np.asarray(forest["roots"])[:, None], len(X), axis=1)
    rows = np.arange(len(X))[None, :]
    while True:
        left = forest["children_left"][node]
        leaf = left < 0
        if leaf.all():
            v = forest["value"][node].mean(axis=0)
            return np.exp(v) if forest["log"] else v
        feat = np.where(leaf, 0, forest["feature"][node]).astype(np.intp)
        go_left = X[rows, feat] <= forest["threshold"][node]
        node = np.where(leaf, node, np.where(go_left, left, forest["children_right"][node]))


if mode == "export":
    import joblib

    model = joblib.load(sys.argv[2])
    model = model[sys.argv[3]] if isinstance(model, dict) else model
    forest_dir = Path(sys.argv[4])
    forest_dir.mkdir(parents=True, exist_ok=True)
    fitted = model
    if hasattr(model, "regressor_"):  # TransformedTargetRegressor fit on log runtime
        model = model.regressor_
        (forest_dir / "log_target").touch()
    if hasattr(model, "_predictors"):
        # gradient boosting predicts baseline + the sum of its trees; with leaf values
        # n_trees x value + baseline, the mean over trees gives the same
        nodes = [p[0].nodes for p in model._predictors]
        base = float(np.ravel(model._baseline_prediction)[0])
        trees = []
        for t in nodes:
            leaf = t["is_leaf"].astype(bool)
            trees.append({"children_left": np.where(leaf, -1, t["left"]), "children_right": np.where(leaf, -1, t["right"])})
            trees[-1] |= {"feature": np.where(leaf, -2, t["feature_idx"]), "threshold": t["num_threshold"]}
            trees[-1]["value"] = np.where(leaf, len(nodes) * t["value"] + base, 0.0)
    else:
        trees = [{"children_left": e.tree_.children_left, "children_right": e.tree_.children_right} for e in model.estimators_]
        for t, e in zip(trees, model.estimators_):
            t |= {"feature": e.tree_.feature, "threshold": e.tree_.threshold, "value": e.tree_.value[:, 0, 0]}
    roots = np.cumsum([0] + [len(t["feature"]) for t in trees])[:-1]
    arrays = {k: [] for k in ARRAYS[:-1]}
    for root, t in zip(roots, trees):
        leaf = t["children_left"] == -1
        arrays["children_left"].append(np.where(leaf, -1, t["children_left"] + root))
        arrays["children_right"].append(np.where(leaf, -1, t["children_right"] + root))
        for k in ("feature", "threshold", "value"):
            arrays[k].append(t[k])
    for (k, v), dt in zip(arrays.items(), [np.int32, np.int32, np.int16, np.float64, np.float64]):
        np.save(forest_dir / f"{k}.npy", np.concatenate(v).astype(dt))
    np.save(forest_dir / "roots.npy", roots.astype(np.int64))
    # check the numpy traversal against sklearn between the forest's split thresholds
    split = np.concatenate(arrays["feature"]) >= 0
    feat, thr = np.concatenate(arrays["feature"])[split], np.concatenate(arrays["threshold"])[split]
    lo = np.array([thr[feat == j].min() if (feat == j).any() else 0.0 for j in range(model.n_features_in_)])
    hi = np.array([thr[feat == j].max() if (feat == j).any() else 1.0 for j in range(model.n_features_in_)])
    X = lo + np.random.default_rng(0).uniform(-0.1, 1.1, size=(500, len(lo))) * (hi - lo)
    diff = np.abs(predict(load_forest(forest_dir), X) - fitted.predict(X)).max()
    info = {"n_trees": len(trees), "n_nodes": int(roots[-1] + len(trees[-1]["feature"])), "model": type(model).__name__}
    info |= {"n_features": int(model.n_features_in_), "max_abs_diff_to_sklearn": float(diff)}
    info["log_target"] = model is not fitted
    info["sklearn_version"] = getattr(model, "_sklearn_version", "unknown")
    (forest_dir / "export.json").write_text(json.dumps(info, indent=2))
    print(info)
    sys.exit()

# --------------------------------------------------------------------- objectives
cache = {}


def forest_features(bench, p, rank, train_frac=1.0):
    if bench == "crabnet":
        # the 27 columns of ~/crabnet_rerun/surrogates_v2/rf/mae.pkl (feature_names_in_);
        # runtime.pkl has the same columns with runtime_rank last
        x = [float(np.round(p[k])) if k in CRABNET_INTEGER else float(p[k]) for k in CRABNET]
        x += [train_frac, p["bias"] == "True", p["criterion"] == "RobustL1"]  # bias, use_RobustL1
        x += [p["elem_prop"] == e for e in ("magpie", "mat2vec", "onehot")]
        return x + [rank]  # mae_rank
    x = [p[k] for k in ("mu1", "mu2", "mu3", "std1", "std2", "std3", "comp1", "comp2")]
    return x + [max(0.0, 1.0 - p["comp1"] - p["comp2"]), 1000.0, 2.0, rank]


def olympus(request):
    if "olympus" not in cache:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(os.environ["OLYMPUS_SOCKET"])
        cache["olympus"] = sock.makefile("rw")
    cache["olympus"].write(json.dumps(request) + "\n")
    cache["olympus"].flush()
    return json.loads(cache["olympus"].readline())


def setup(bench):
    """Load a benchmark once per process; returns its info (noise scale, references)."""
    if ("info", bench) in cache:
        return cache["info", bench]
    if bench in FORESTS:
        cache["forest", bench] = load_forest(BENCH_DIR / "forests" / bench)
        info_file = BENCH_DIR / "forests" / bench / "noise.json"
        if not info_file.exists():
            # root-mean-square deviation of the rank noise from the noise-free value
            P = feasible_sample(bench, 4000, np.random.default_rng(0))
            u = np.random.default_rng(1).uniform(size=(len(P), 16))
            clean = predict(cache["forest", bench], [forest_features(bench, p, 0.5) for p in P])
            X = [forest_features(bench, p, r) for p, row in zip(P, u) for r in row]
            dev = predict(cache["forest", bench], X).reshape(u.shape) - clean[:, None]
            info = {"rank_noise_rms": float(np.sqrt((dev**2).mean())), "uniform_std": float(clean.std())}
            info |= {"rank_noise_sd_per_set_p5_p95": np.percentile(dev.std(axis=1), [5, 95]).tolist()}
            tmp = info_file.with_suffix(f".{os.getpid()}")
            tmp.write_text(json.dumps(info, indent=2))
            tmp.replace(info_file)
        info = json.loads(info_file.read_text())
    else:
        info = olympus({"init": bench})
    cache["info", bench] = info
    return info


def objective(bench, noise, P, seeds):
    """Observed and noise-free values (benchmark units) for parameter dicts P."""
    b = BENCHMARKS[bench]
    info = setup(bench)
    if bench in FORESTS:
        forest = cache["forest", bench]
        clean = predict(forest, [forest_features(bench, p, 0.5) for p in P])
        rng = [np.random.default_rng([s, 2023]) for s in seeds]
        if noise == "rank":
            observed = predict(forest, [forest_features(bench, p, r.uniform()) for p, r in zip(P, rng)])
        elif noise == "gauss":
            observed = clean + info["rank_noise_rms"] * np.array([r.standard_normal() for r in rng])
        else:
            observed = clean
        return observed, clean
    X = []
    for p in P:
        p = dict(p)
        if bench == "oer_plate_3496":
            p["la_load"] = max(0.0, 1.0 - sum(p[k] for k in OER))
        X.append([p[k] for k in b["order"]])
    out = olympus({"x": X, "seed": int(seeds[0]) % 2**32})
    clean = np.array(out["noise_free"])
    return (np.array(out["observed"]) if noise != "none" else clean), clean


def crabnet_pair(P, train_frac, keys):
    """Observed and noise-free MAE (eV) and A100 runtime (s) of the v2 surrogates for
    parameter dicts P at the given train_frac values. Each (seed, evaluation) key seeds
    its rank noise, mae_rank and runtime_rank ~ U(0, 1) drawn independently; rank 0.5
    gives the noise-free values. noise_free_full is the noise-free MAE at train_frac = 1."""
    for name in ("crabnet", "crabnet_runtime"):
        if ("forest", name) not in cache:
            cache["forest", name] = load_forest(BENCH_DIR / "forests" / name)
    u = np.array([np.random.default_rng([*k, 2023]).uniform(size=2) for k in keys]).reshape(-1, 2)
    half, full = [0.5] * len(P), [1.0] * len(P)

    def f(name, tf, rank):
        return predict(cache["forest", name], [forest_features("crabnet", p, r, t) for p, t, r in zip(P, tf, rank)])

    return {
        "observed": f("crabnet", train_frac, u[:, 0]),
        "noise_free": f("crabnet", train_frac, half),
        "noise_free_full": f("crabnet", full, half),
        "observed_runtime_s": f("crabnet_runtime", train_frac, u[:, 1]),
        "noise_free_runtime_s": f("crabnet_runtime", train_frac, half),
    }


def mf_budget():
    """GPU-time budget of the multi-fidelity test (computed once): B = 50 x the median
    noise-free A100 runtime at train_frac = 1 over 4,000 feasible uniform random sets."""
    path = BENCH_DIR / "budget.json"
    if not path.exists():
        P = feasible_sample("crabnet", 4000, np.random.default_rng(0))
        runtime = crabnet_pair(P, [1.0] * len(P), [(0, 0)] * len(P))["noise_free_runtime_s"]
        info = {"median_runtime_s": float(np.median(runtime)), "B_s": N_EVAL * float(np.median(runtime))}
        info |= {"n_sets": len(P), "runtime_s_p5_p95": np.percentile(runtime, [5, 95]).tolist()}
        tmp = path.with_suffix(f".{os.getpid()}")
        tmp.write_text(json.dumps(info, indent=2))
        tmp.replace(path)
    return json.loads(path.read_text())


# ----------------------------------------------------------------------- designs
def from_unit(bench, U):
    b = BENCHMARKS[bench]
    lo = np.array([v[0] for v in b["floats"].values()], dtype=float)
    hi = np.array([v[1] for v in b["floats"].values()], dtype=float)
    nf = len(lo)
    P = []
    for u in np.atleast_2d(U):
        p = dict(zip(b["floats"], (lo + u[:nf] * (hi - lo)).tolist()))
        for j, (k, vals) in enumerate(b["choices"].items()):
            p[k] = vals[min(int(u[nf + j] * len(vals)), len(vals) - 1)]
        P.append(p)
    return P


def violation(bench, p):
    return max([sum(c * p[k] for k, c in coef.items()) - rhs for coef, rhs in BENCHMARKS[bench]["linear"]] + [0.0])


def feasible_sample(bench, n, rng):
    P = []
    while len(P) < n:
        P += [p for p in from_unit(bench, rng.uniform(size=(20 * n, BENCHMARKS[bench]["dim"]))) if violation(bench, p) <= 0]
    return P[:n]


def design(bench, method, seed):
    """First N_EVAL feasible points of a non-adaptive design."""
    from scipy.stats import qmc

    b, rng = BENCHMARKS[bench], np.random.default_rng(seed)
    d, n = b["dim"], 2**10
    while True:
        if method == "random":
            U = rng.uniform(size=(n, d))
        elif method == "sobol":
            U = qmc.Sobol(d, scramble=True, seed=seed).random(n)
        elif method == "lhs":
            U = qmc.LatinHypercube(d, seed=seed).random(n)
        else:
            # full-factorial grid, L levels per numeric variable (the smallest L >= 3
            # with at least N_EVAL feasible points) times all categorical levels, in a
            # random order
            n_combo = int(np.prod([len(v) for v in b["choices"].values()] or [1]))
            for L in range(3, 50):
                total = L ** len(b["floats"]) * n_combo
                if total <= 2e6:
                    idx = np.indices([L] * len(b["floats"]) + [len(v) for v in b["choices"].values()])
                    idx = idx.reshape(d, -1).T
                else:
                    idx = np.hstack(
                        [rng.integers(0, L, (20000, len(b["floats"])))]
                        + [rng.integers(0, len(v), (20000, 1)) for v in b["choices"].values()]
                    )
                    idx = np.unique(idx, axis=0)
                U = np.hstack(
                    [idx[:, : len(b["floats"])] / (L - 1)]
                    + [(idx[:, [len(b["floats"]) + j]] + 0.5) / len(v) for j, v in enumerate(b["choices"].values())]
                )
                ok = [violation(bench, p) <= 1e-12 for p in from_unit(bench, U)]
                if sum(ok) >= N_EVAL:
                    U = U[ok][rng.permutation(sum(ok))]
                    break
        P = [p for p in from_unit(bench, U) if violation(bench, p) <= 1e-12]
        if len(P) >= N_EVAL:
            return P[:N_EVAL]
        n *= 4


def constraint_repair(bench):
    """pymoo repair for the linear constraints (GA and NSGA-II)."""
    from pymoo.core.repair import Repair

    b = BENCHMARKS[bench]
    names = b["names"]
    groups = []  # chains a <= b <= c from order constraints (shared bounds)
    for coef, rhs in b["linear"]:
        if rhs == 0.0:
            a, c = [k for k, v in coef.items() if v == 1.0][0], [k for k, v in coef.items() if v == -1.0][0]
            g = next((g for g in groups if a in g or c in g), None)
            if g is None:
                groups.append([a, c])
            elif a in g and c not in g:
                g.insert(g.index(a) + 1, c)
            elif c in g and a not in g:
                g.insert(g.index(c), a)
    sums = [[names.index(k) for k in coef] for coef, rhs in b["linear"] if rhs != 0.0]

    class ConstraintRepair(Repair):
        # order constraints share bounds and summed variables live in [0, 1], so
        # the repair works in unit coordinates: sort chains, rescale sums above 1
        def _do(self, problem, X, **kwargs):
            X = np.array(X, dtype=float)
            for g in groups:
                ix = [names.index(k) for k in g]
                X[:, ix] = np.sort(X[:, ix], axis=1)
            for ix in sums:
                total = X[:, ix].sum(axis=1, keepdims=True)
                X[:, ix] = np.where(total > 1.0, X[:, ix] / total, X[:, ix])
            return X

    return ConstraintRepair()


# --------------------------------------------------------------------- campaigns
def read_log(path):
    if not Path(path).exists():
        return []
    rows = []
    for line in Path(path).read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # line cut by a kill
            pass
    return rows


def run_campaign(bench, noise, method, seed, log_path, previous):
    """Run (or resume) one campaign, appending one JSON line per evaluation."""
    b = BENCHMARKS[bench]
    sign = 1.0 if b["minimize"] else -1.0
    key = f"{bench}/{noise}/{method}/{seed}"
    attempt = max([r["attempt"] for r in previous] + [0])
    done = [r for r in previous if r["attempt"] == attempt and "iteration" in r]
    if method not in MODEL_BASED or len(done) < N_INIT:
        attempt, done = attempt + 1, []
    rows = list(done)
    t_offset = done[-1]["wall_time_s"] if done else 0.0
    t0 = time.perf_counter()
    buffered = method not in MODEL_BASED

    def log(row):
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def evaluate_batch(P):
        P = [p for p in P][: N_EVAL - len(rows)]
        its = list(range(len(rows) + 1, len(rows) + 1 + len(P)))
        observed, clean = objective(bench, noise, P, [seed * 1000 + i for i in its])
        for p, i, y, c in zip(P, its, observed, clean):
            row = {"campaign": key, "attempt": attempt, "iteration": i, "observed": float(y)}
            row |= {"noise_free": float(c), "wall_time_s": t_offset + time.perf_counter() - t0}
            row |= {"violation": violation(bench, p), "params": p}
            rows.append(row)
            if not buffered:
                log(row)
        return [sign * float(y) for y in observed]

    def out_of_time(step_s):
        return time.time() - T_START > TIME_LIMIT - max(1.5 * step_s, 30.0)

    rng = np.random.default_rng(seed)
    if method in ("random", "sobol", "lhs", "grid"):
        P = design(bench, method, seed)
        for i in range(0, N_EVAL, 10):
            evaluate_batch(P[i : i + 10])

    elif method == "ga":
        from pymoo.algorithms.soo.nonconvex.ga import GA
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize

        class BenchmarkProblem(Problem):
            def _evaluate(self, X, out, *args, **kwargs):
                n_left = N_EVAL - len(rows)
                F = evaluate_batch(from_unit(bench, X[:n_left])) if n_left > 0 else []
                out["F"] = np.array(F + [np.inf] * (len(X) - len(F)))

        algorithm = GA(pop_size=10, repair=constraint_repair(bench), eliminate_duplicates=True)
        minimize(BenchmarkProblem(n_var=b["dim"], n_obj=1, xl=0.0, xu=1.0), algorithm, ("n_eval", N_EVAL), seed=seed)

    elif method in ("ax", "ax_saasbo"):
        import torch
        from ax import ChoiceParameterConfig, Client, RangeParameterConfig
        from ax.adapter.registry import Generators
        from ax.generation_strategy.generation_node import GenerationStep
        from ax.generation_strategy.generation_strategy import GenerationStrategy
        from ax.generators.torch.botorch_modular.surrogate import ModelConfig, SurrogateSpec
        from botorch.models.fully_bayesian import SaasFullyBayesianSingleTaskGP

        torch.set_num_threads(1)
        client = Client(random_seed=seed + 1000 * attempt)
        params = [RangeParameterConfig(name=k, bounds=(float(lo), float(hi)), parameter_type="float") for k, (lo, hi) in b["floats"].items()]
        params += [ChoiceParameterConfig(name=k, values=v, parameter_type="str", is_ordered=False) for k, v in b["choices"].items()]
        client.configure_experiment(parameters=params, parameter_constraints=b["constraints"] or None)
        client.configure_optimization(objective="-loss")
        for r in done:  # resume: the logged evaluations become completed trials
            idx = client.attach_trial(parameters=r["params"])
            client.complete_trial(trial_index=idx, raw_data={"loss": sign * r["observed"]})
        bo_kwargs = {}
        if method == "ax_saasbo":
            bo_kwargs = {"surrogate_spec": SurrogateSpec(model_configs=[ModelConfig(botorch_model_class=SaasFullyBayesianSingleTaskGP)])}
        steps = [] if done else [GenerationStep(generator=Generators.SOBOL, num_trials=N_INIT, generator_kwargs={"seed": seed})]
        steps += [GenerationStep(generator=Generators.BOTORCH_MODULAR, num_trials=-1, generator_kwargs=bo_kwargs)]
        client.set_generation_strategy(GenerationStrategy(name=method, nodes=steps))
        step_s = 0.0
        while len(rows) < N_EVAL:
            if out_of_time(step_s):
                return "paused"
            t = time.perf_counter()
            for idx, p in client.get_next_trials(max_trials=1).items():
                client.complete_trial(trial_index=idx, raw_data={"loss": evaluate_batch([p])[0]})
            step_s = time.perf_counter() - t

    elif method == "bofire":
        import bofire.strategies.api as strategies
        import torch
        from bofire.data_models.constraints.api import LinearInequalityConstraint
        from bofire.data_models.domain.api import Constraints, Domain, Inputs, Outputs
        from bofire.data_models.features.api import CategoricalInput, ContinuousInput, ContinuousOutput
        from bofire.data_models.objectives.api import MinimizeObjective
        from bofire.data_models.strategies.api import RandomStrategy, SoboStrategy

        torch.set_num_threads(1)
        inputs = [ContinuousInput(key=k, bounds=(float(lo), float(hi))) for k, (lo, hi) in b["floats"].items()]
        inputs += [CategoricalInput(key=k, categories=v) for k, v in b["choices"].items()]
        cons = [LinearInequalityConstraint(features=list(c), coefficients=list(c.values()), rhs=rhs) for c, rhs in b["linear"]]
        domain = Domain(
            inputs=Inputs(features=inputs),
            outputs=Outputs(features=[ContinuousOutput(key="loss", objective=MinimizeObjective())]),
            constraints=Constraints(constraints=cons),
        )
        if done:
            X = pd.DataFrame([r["params"] for r in done])[b["names"]]
            experiments = X.assign(loss=[sign * r["observed"] for r in done], valid_loss=1)
        else:
            X = strategies.map(RandomStrategy(domain=domain, seed=seed)).ask(N_INIT)[b["names"]]
            experiments = X.assign(loss=evaluate_batch(X.to_dict("records")), valid_loss=1)
        sobo = strategies.map(SoboStrategy(domain=domain, seed=seed + 1000 * attempt))
        sobo.tell(experiments)
        step_s = 0.0
        while len(rows) < N_EVAL:
            if out_of_time(step_s):
                return "paused"
            t = time.perf_counter()
            X = sobo.ask(1)[b["names"]].reset_index(drop=True)
            sobo.tell(X.assign(loss=evaluate_batch(X.to_dict("records")), valid_loss=1))
            step_s = time.perf_counter() - t

    if buffered:
        with open(log_path, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
    with open(log_path, "a") as f:
        f.write(json.dumps({"campaign": key, "attempt": attempt, "done": True, "n": len(rows)}) + "\n")
    return "done"


def run_mfmo(test, noise, method, seed, log_path, previous):
    """Run (or resume) one campaign of the multi-fidelity or multi-objective test (rank
    noise), appending one JSON line per evaluation. The BoFire methods resume from the
    logged evaluations of their latest attempt; the others restart."""
    b, names = BENCHMARKS["crabnet"], BENCHMARKS["crabnet"]["names"]
    key = f"{test}/{noise}/{method}/{seed}"
    resumable = method in MFMO_MODEL_BASED
    attempt = max([r["attempt"] for r in previous] + [0])
    done = [r for r in previous if r["attempt"] == attempt and "iteration" in r]
    if not resumable or len(done) < N_INIT:
        attempt, done = attempt + 1, []
    rows = list(done)
    t_offset = done[-1]["wall_time_s"] if done else 0.0
    t0 = time.perf_counter()
    budget = mf_budget()["B_s"] * MF_BUDGET_SCALE if test == "crabnet_mf" else None

    def log(row):
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def spent():
        if test == "crabnet_mf":  # stop after the evaluation that reaches the budget
            return bool(rows) and rows[-1]["cum_cost_s"] >= budget
        return len(rows) >= N_EVAL_MO

    def evaluate(P, train_frac, extra=None):
        """Evaluate sets P at their train_frac; returns what the optimizer sees: the
        observed MAE (crabnet_mf) or [MAE, log10 runtime] (crabnet_mo)."""
        if test == "crabnet_mo":
            P = P[: N_EVAL_MO - len(rows)]
        its = list(range(len(rows) + 1, len(rows) + 1 + len(P)))
        v = crabnet_pair(P, train_frac, [(seed, i) for i in its])
        for j, (p, i) in enumerate(zip(P, its)):
            row = {"campaign": key, "attempt": attempt, "iteration": i, "train_frac": float(train_frac[j])}
            row |= {k: float(a[j]) for k, a in v.items()}
            if test == "crabnet_mf":
                cost = row["noise_free_runtime_s"]
                row |= {"cost_s": cost, "cum_cost_s": (rows[-1]["cum_cost_s"] if rows else 0.0) + cost}
            row |= {"wall_time_s": t_offset + time.perf_counter() - t0, "violation": violation("crabnet", p), "params": p}
            rows.append(row | (extra or {}))
            if resumable:
                log(rows[-1])
        new = rows[len(rows) - len(P) :]
        if test == "crabnet_mf":
            return [r["observed"] for r in new]
        return [[r["observed"], float(np.log10(r["observed_runtime_s"]))] for r in new]

    def out_of_time(step_s):
        return time.time() - T_START > TIME_LIMIT - max(1.5 * step_s, 30.0)

    if test == "crabnet_mo" and method in ("random", "sobol"):
        P = design("crabnet", method, seed)
        evaluate(P, [1.0] * len(P))

    elif method == "random":  # crabnet_mf: uniform random feasible sets at train_frac = 1
        P = feasible_sample("crabnet", 500, np.random.default_rng(seed))
        while not spent():
            evaluate([P[len(rows)]], [1.0])

    elif method == "screen":
        # crabnet_mf, two stages: the random sets above at train_frac = 1/9 until half
        # the budget is spent, then the screened sets at 1, best observed MAE first
        P = feasible_sample("crabnet", 2000, np.random.default_rng(seed))
        while not rows or rows[-1]["cum_cost_s"] < budget / 2:
            evaluate([P[len(rows)]], [1 / 9])
        for i in np.argsort([r["observed"] for r in rows]):
            if spent():
                break
            evaluate([P[i]], [1.0])

    elif method in ("hyperband", "tpe_hyperband"):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        pruner = optuna.pruners.HyperbandPruner(min_resource=1, max_resource=9, reduction_factor=3)
        sampler = (optuna.samplers.TPESampler if method == "tpe_hyperband" else optuna.samplers.RandomSampler)(seed=seed)
        study = optuna.create_study(study_name=key, sampler=sampler, pruner=pruner)
        while not spent():
            trial = study.ask()
            p = {k: trial.suggest_float(k, lo, hi) for k, (lo, hi) in b["floats"].items()}
            p |= {k: trial.suggest_categorical(k, v) for k, v in b["choices"].items()}
            if violation("crabnet", p) > 0:  # infeasible: no run, no cost
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                continue
            # a new run at each step (training-set size cannot be warm-started)
            for step, tf in ((1, 1 / 9), (3, 1 / 3), (9, 1.0)):
                y = evaluate([p], [tf], {"trial": trial.number, "rung": step})[0]
                trial.report(y, step)
                if step == 9:
                    study.tell(trial, y)
                elif trial.should_prune():
                    study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                    break
                if spent():
                    break

    elif method == "nsga2":
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize

        class TwoObjectives(Problem):
            def _evaluate(self, X, out, *args, **kwargs):
                n_left = N_EVAL_MO - len(rows)
                F = evaluate(from_unit("crabnet", X[:n_left]), [1.0] * len(X)) if n_left > 0 else []
                out["F"] = np.array(F + [[np.inf, np.inf]] * (len(X) - len(F)))

        algorithm = NSGA2(pop_size=10, repair=constraint_repair("crabnet"))
        minimize(TwoObjectives(n_var=b["dim"], n_obj=2, xl=0.0, xu=1.0), algorithm, ("n_eval", N_EVAL_MO), seed=seed)

    else:  # bofire, bofire_mf, bofire_mobo
        import bofire.strategies.api as strategies
        import torch
        from bofire.data_models.constraints.api import LinearInequalityConstraint
        from bofire.data_models.domain.api import Constraints, Domain, Inputs, Outputs
        from bofire.data_models.enum import CategoricalEncodingEnum
        from bofire.data_models.features.api import CategoricalInput, CategoricalTaskInput, ContinuousInput, ContinuousOutput
        from bofire.data_models.objectives.api import MinimizeObjective
        from bofire.data_models.strategies.api import MoboStrategy, MultiFidelityVarianceBasedStrategy, RandomStrategy, SoboStrategy
        from bofire.data_models.surrogates.api import BotorchSurrogates, MultiTaskGPSurrogate

        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
        inputs = [ContinuousInput(key=k, bounds=(float(lo), float(hi))) for k, (lo, hi) in b["floats"].items()]
        inputs += [CategoricalInput(key=k, categories=v) for k, v in b["choices"].items()]
        cons = [LinearInequalityConstraint(features=list(c), coefficients=list(c.values()), rhs=rhs) for c, rhs in b["linear"]]
        outputs = ["mae", "log10_runtime"] if test == "crabnet_mo" else ["mae"]
        task = [CategoricalTaskInput(key="fidelity", categories=list(FIDELITY), fidelities=[0, 1, 2])] if method == "bofire_mf" else []
        label = {v: k for k, v in FIDELITY.items()}

        def domain(extra):
            return Domain(
                inputs=Inputs(features=inputs + extra),
                outputs=Outputs(features=[ContinuousOutput(key=k, objective=MinimizeObjective()) for k in outputs]),
                constraints=Constraints(constraints=cons),
            )

        def experiments(rs):
            X = pd.DataFrame([r["params"] for r in rs])[names]
            if task:
                X["fidelity"] = [label[r["train_frac"]] for r in rs]
            X["mae"] = [r["observed"] for r in rs]
            if test == "crabnet_mo":
                X["log10_runtime"] = [np.log10(r["observed_runtime_s"]) for r in rs]
            return X.assign(**{f"valid_{k}": 1 for k in outputs})

        if not done:
            # the bofire campaigns' 10 random sets; bofire_mf runs them at train_frac
            # 1/9, 1/3, 1, 1/9, ... so that every fidelity is observed before its first ask
            X = strategies.map(RandomStrategy(domain=domain([]), seed=seed)).ask(N_INIT)[names]
            tf = [[1 / 9, 1 / 3, 1.0][i % 3] for i in range(N_INIT)] if task else [1.0] * N_INIT
            evaluate(X.to_dict("records"), tf)
        data_model = {"bofire": SoboStrategy, "bofire_mf": MultiFidelityVarianceBasedStrategy, "bofire_mobo": MoboStrategy}[method]
        kwargs = {}
        if task:
            # the default MultiTaskGP spec except for ordinal codes for bias, criterion and
            # elem_prop: BoFire 0.5.0 one-hot encodes them inside the botorch model, and
            # MultiTaskGP.posterior counts the columns before that, takes the inputs for
            # ones without the task column and predicts all three tasks (ask fails)
            codes = {k: CategoricalEncodingEnum.ORDINAL for k in list(b["choices"]) + ["fidelity"]}
            spec = MultiTaskGPSurrogate(inputs=domain(task).inputs, outputs=domain(task).outputs, categorical_encodings=codes)
            kwargs["surrogate_specs"] = BotorchSurrogates(surrogates=[spec])
        strategy = strategies.map(data_model(domain=domain(task), seed=seed + 1000 * attempt, **kwargs))
        strategy.tell(experiments(rows))
        step_s = 0.0
        while not spent():
            if out_of_time(step_s):
                return "paused"
            t = time.perf_counter()
            X = strategy.ask(1).reset_index(drop=True)
            n = len(rows)
            evaluate(X[names].to_dict("records"), [FIDELITY[X["fidelity"][0]]] if task else [1.0])
            strategy.tell(experiments(rows[n:]))
            step_s = time.perf_counter() - t

    if not resumable:
        with open(log_path, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
    with open(log_path, "a") as f:
        f.write(json.dumps({"campaign": key, "attempt": attempt, "done": True, "n": len(rows)}) + "\n")
    return "done"


def reference(bench, log_path):
    """Best noise-free value on 2**14 feasible Sobol points, plus noise statistics."""
    from scipy.stats import qmc

    b = BENCHMARKS[bench]
    sign = 1.0 if b["minimize"] else -1.0
    P = [p for p in from_unit(bench, qmc.Sobol(b["dim"], scramble=True, seed=0).random(2**14)) if violation(bench, p) <= 0]
    clean = np.concatenate([objective(bench, "none", P[i : i + 512], [0])[1] for i in range(0, len(P), 512)])
    best = int(np.argmin(sign * clean))
    row = {"campaign": f"{bench}/reference", "n_points": len(P), "best_noise_free": float(clean[best])}
    row |= {"best_params": P[best], "sobol_std": float(clean.std()), "info": setup(bench)}
    for noise in b["noise"][1:]:
        Q = P[:500]
        obs, cl = objective(bench, noise, Q, list(range(len(Q))))
        row[f"noise_rms_{noise}"] = float(np.sqrt(np.mean((np.asarray(obs) - cl) ** 2)))
    with open(log_path, "a") as f:
        f.write(json.dumps(row, default=float) + "\n")
        f.write(json.dumps({"campaign": f"{bench}/reference", "done": True}) + "\n")


# ----------------------------------------------------------------------- figures
# Drawn at the printed width (text width of the journal template, 372 pt, or of the
# supplementary information, 16.2 cm), so that the lettering prints at 7 to 8 pt.
# collect and collect_mfmo call these with the tables they compute; plot redraws them
# from the committed results.
W_PAPER, W_SI = 372 / 72.27, 16.2 / 2.54
LABELS = {"random": "Random", "grid": "Grid", "sobol": "Sobol", "lhs": "LHS", "ga": "GA (pymoo)", "ax": "Ax (default)"}
LABELS |= {"ax_saasbo": "Ax + SAASBO", "bofire": "BoFire"}
NAMES = {"crabnet": "CrabNet v2", "particle_packing": "Particle packing", "fullerenes": "Fullerenes", "suzuki_i": "Suzuki i"}
NAMES |= {"hplc": "HPLC", "oer_plate_3496": "OER plate", "branin": "Branin", "levy": "Levy", "styblinski_tang": "Styblinski-Tang"}
COLORS = dict(zip(METHODS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]))
MARKERS = dict(zip(METHODS, "osD^vPXh"))
DESIGNS = ("random", "grid", "sobol", "lhs")
MF_LABELS = {"random": "Random", "sobol": "Sobol", "nsga2": "NSGA-II (pymoo)", "bofire": "BoFire, train_frac = 1"}
MF_LABELS |= {"bofire_mf": "BoFire multi-fidelity", "hyperband": "Hyperband (Optuna)", "bofire_mobo": "BoFire MOBO"}
MF_LABELS |= {"tpe_hyperband": "TPE + Hyperband (Optuna)", "screen": "Screening at 1/9, then 1"}
MF_COLORS = {"random": "#257de0", "sobol": "#00b894", "nsga2": "#ee7fac", "bofire": "#ec4647", "bofire_mf": "#6a4ce2"}
MF_COLORS |= {"hyperband": "#f2a600", "bofire_mobo": "#ec4647", "tpe_hyperband": "#00a3a3", "screen": "#4d4d4d"}
MF_MARKERS = {"random": "o", "sobol": "D", "nsga2": "v", "bofire": "h", "bofire_mf": "p", "hyperband": "^"}
MF_MARKERS |= {"bofire_mobo": "h", "tpe_hyperband": "d", "screen": "s"}


def pyplot():
    """pyplot with the style of the figures, imported only by the modes that draw."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    plt.rcParams.update({"legend.fontsize": 7.5, "legend.title_fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666"})
    plt.rcParams.update({"xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#191919", "text.color": "#191919"})
    return plt


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=300)
    fig.clear()


def part(ax, letter):
    return ax.set_title(f"({letter})", loc="left", fontweight="bold", fontsize=8, pad=3)


def align_parts(fig, labels):
    """Move part labels to the left edge of their panel's tick and axis labels."""
    fig.canvas.draw()
    for ax, t in labels:
        t.set_x(ax.transAxes.inverted().transform(ax.get_tightbbox().p0)[0])


def front(F):
    """Non-dominated rows of F, both columns minimized, sorted by the first."""
    F = F[np.lexsort((F[:, 1], F[:, 0]))]
    return F[F[:, 1] < np.minimum.accumulate(np.r_[np.inf, F[:-1, 1]])]


def fig_comparison(stem, rankings, agreement, noise_effect):
    """(a) gain over random search after N_EVAL evaluations, (b) agreement of the
    method rankings between benchmarks, (c) effect of noise on the adaptive methods."""
    plt = pyplot()
    from matplotlib.colors import LinearSegmentedColormap

    benches = [b for b in BENCHMARKS if b in set(rankings["benchmark"])]
    own = {b: BENCHMARKS[b]["noise"][1] for b in benches}
    fig = plt.figure(figsize=(W_PAPER, 5.7), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.02)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.12])
    ax = top.subplots()
    YLO = -2.0  # points below are drawn at YLO with their value
    for i, b in enumerate(benches):
        r = rankings[(rankings["benchmark"] == b) & (rankings["noise"] == own[b])].set_index("method")
        for j, m in enumerate(METHODS):
            if m not in r.index:
                continue
            x = i + (j - 3.5) * 0.1
            y, lo, hi = r.loc[m, ["gain_mean", "gain_ci_lo", "gain_ci_hi"]]
            ax.plot([x, x], [max(lo, YLO), max(hi, YLO)], color=COLORS[m], lw=1.0, solid_capstyle="round")
            ax.plot(x, max(y, YLO), MARKERS[m], color=COLORS[m], ms=4, mec="white", mew=0.5, zorder=3)
            if y < YLO:
                ax.annotate(f"{y:.1f}".replace("-", "−"), (x, YLO), xytext=(0, -5), textcoords="offset points",
                            ha="center", va="top", fontsize=7, color="#666666")  # fmt: skip
    ax.axhline(0, color="#666666", lw=0.8, ls=":")
    ax.axhline(1, color="#666666", lw=0.8, ls=":")
    short = {"crabnet": "CrabNet\nv2", "particle_packing": "Particle\npacking", "oer_plate_3496": "OER\nplate", "styblinski_tang": "Styblinski-\nTang"}
    ax.set_xticks(range(len(benches)), [short.get(b, NAMES[b]) for b in benches])
    ax.set_ylabel("gain over random search")
    ax.set_xlim(-0.6, len(benches) - 0.4)
    ax.set_ylim(YLO - 0.5, 1.15)
    ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)
    # designs in the first row of the legend, adaptive methods in the second
    order = [m for pair in zip(METHODS[:4], METHODS[4:]) for m in pair]
    dots = [plt.Line2D([], [], ls="none", marker=MARKERS[m], color=COLORS[m], ms=4.5, mec="white", mew=0.5, label=LABELS[m]) for m in order]
    ax.legend(handles=dots, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, handletextpad=0.2, columnspacing=1.4)
    parts = [(ax, part(ax, "a"))]

    axb, axc = bottom.subplots(1, 2, width_ratios=[1.3, 1])
    sub = agreement[agreement["condition"] == "noisy"]
    n = len(benches)
    mat = np.full((n, n), np.nan)
    for _, r in sub.iterrows():
        i, j = benches.index(r["benchmark_a"]), benches.index(r["benchmark_b"])
        mat[j, i] = r["spearman"]
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#1757ac"])
    axb.imshow(np.ma.masked_invalid(mat[1:, :-1]), cmap=cmap, vmin=-1, vmax=1)
    for i in range(1, n):
        for j in range(i):
            if np.isfinite(mat[i, j]):
                txt = f"{mat[i, j]:.2f}".replace("0.", ".").replace("-", "−")
                axb.text(j, i - 1, txt, ha="center", va="center", fontsize=7, color="white" if abs(mat[i, j]) > 0.6 else "#191919")
    axb.set_xticks(range(n - 1), [NAMES[b] for b in benches[:-1]], rotation=60, ha="right", rotation_mode="anchor")
    axb.set_yticks(range(n - 1), [NAMES[b] for b in benches[1:]])
    axb.spines[:].set_visible(False)
    axb.tick_params(length=0)
    parts.append((axb, part(axb, "b")))

    adaptive = ["ga", "ax", "ax_saasbo", "bofire"]
    cats = [(b, own[b], "none", NAMES[b]) for b in benches]
    if "crabnet" in benches:
        cats.insert(1, ("crabnet", "rank", "gauss", "CrabNet v2, uneven\nminus constant noise"))
    for i, (b, nz, base, _) in enumerate(cats):
        r = noise_effect[(noise_effect["benchmark"] == b) & (noise_effect["noise"] == nz) & (noise_effect["baseline"] == base)]
        r = r.set_index("method")
        for j, m in enumerate(adaptive):
            if m in r.index:
                y = i + (j - 1.5) * 0.19
                d, lo, hi = r.loc[m, ["difference", "ci_lo", "ci_hi"]]
                axc.plot([lo, hi], [y, y], color=COLORS[m], lw=1.0, solid_capstyle="round")
                axc.plot(d, y, MARKERS[m], color=COLORS[m], ms=4, mec="white", mew=0.5, zorder=3)
    axc.axvline(0, color="#666666", lw=0.8, ls=":")
    if "crabnet" in benches:
        axc.axhline(1.5, color="#e6e6e6", lw=0.5)
    axc.set_yticks(range(len(cats)), [c[3] for c in cats])
    axc.set_ylim(len(cats) - 0.5, -0.5)
    axc.tick_params(axis="y", length=0)
    axc.set_xlabel("change in gain\nwith noise")
    axc.set_xticks([-1, -0.5, 0, 0.5])
    axc.grid(axis="x", color="#e6e6e6", lw=0.5)
    axc.set_axisbelow(True)
    parts.append((axc, part(axc, "c")))
    align_parts(fig, parts)
    save(fig, stem)


def fig_convergence(stem, ev, R, ref_loss):
    """Gain over random search against the number of evaluations, one panel per
    benchmark with its own noise model (supplementary information)."""
    plt = pyplot()
    benches = [b for b in BENCHMARKS if b in set(ev["benchmark"])]
    own = {b: BENCHMARKS[b]["noise"][1] for b in benches}
    curve = ev[ev["noise"] == ev["benchmark"].map(own)].copy()
    curve["gain"] = [(R[(b, nz)] - y) / (R[(b, nz)] - ref_loss[b]) for b, nz, y in zip(curve["benchmark"], curve["noise"], curve["best_loss"])]
    fig, axes = plt.subplots(3, 3, figsize=(W_SI, 6.3), sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.03, hspace=0.03)
    for axk, b in zip(axes.flat, benches):
        for k, m in enumerate(METHODS):
            c = curve[(curve["benchmark"] == b) & (curve["method"] == m)].groupby("iteration")["gain"].mean()
            if len(c):
                axk.plot(c.index, c, "--" if m in DESIGNS else "-", color=COLORS[m], lw=1.1, marker=MARKERS[m], ms=3.5,
                         markevery=(k + 2, 10), mec="white", mew=0.4)  # fmt: skip
        axk.axhline(0, color="#666666", lw=0.6, ls=":")
        axk.axhline(1, color="#666666", lw=0.6, ls=":")
        axk.text(0.03, 0.97, NAMES[b] + "\n" + long_label(b, sep=", ").split(", ", 1)[1], transform=axk.transAxes, va="top", fontsize=8)
        axk.grid(color="#eeeeee", lw=0.5)
    axes.flat[0].set(ylim=(-3, 2.15), xlim=(1, N_EVAL), yticks=[-3, -2, -1, 0, 1])
    for axk in axes[-1]:
        axk.set_xlabel("evaluation")
    for axk in axes[:, 0]:
        axk.set_ylabel("gain over random search")
    lines = [plt.Line2D([], [], ls="--" if m in DESIGNS else "-", color=COLORS[m], lw=1.1, marker=MARKERS[m], ms=3.5, mec="white", mew=0.4, label=LABELS[m]) for m in METHODS]
    fig.legend(handles=lines, loc="outside lower center", ncol=4, frameon=False, fontsize=8, handlelength=2.6, columnspacing=1.5)
    save(fig, stem)


def long_label(b, sep="\n"):
    s = BENCHMARKS[b]
    tags = f"{s['dim']}-D" + (" mixed" if s["choices"] else "") + (", constrained" if s["constraints"] else "")
    return NAMES[b] + sep + tags.replace(", ", sep if sep == "\n" else ", ")


def fig_crabnet(stem, ev, camp, ref_loss):
    """CrabNet in its own units: (a) best noise-free MAE so far, mean and standard
    error over campaigns; (b) after N_EVAL evaluations, one dot per campaign with the
    mean and standard error."""
    plt = pyplot()
    fig, (axk, axs) = plt.subplots(1, 2, figsize=(W_PAPER, 2.75), width_ratios=[1.3, 1], layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.04)
    n_used = {}
    for k, m in enumerate(METHODS):
        c = ev[(ev["benchmark"] == "crabnet") & (ev["noise"] == "rank") & (ev["method"] == m)]
        c = c.pivot(index="iteration", columns="seed", values="best_loss")
        if c.shape[1]:
            mean, se = c.mean(axis=1), c.std(axis=1, ddof=1) / np.sqrt(c.shape[1])
            axk.plot(c.index, mean, "--" if m in DESIGNS else "-", color=COLORS[m], lw=1.1, label=LABELS[m], marker=MARKERS[m],
                     ms=3.5, markevery=(k + 2, 10), mec="white", mew=0.4)  # fmt: skip
            axk.fill_between(c.index, mean - se, mean + se, color=COLORS[m], alpha=0.15, lw=0)
            n_used[m] = c.shape[1]
    for axx in (axk, axs):
        axx.axhline(ref_loss["crabnet"], color="#666666", lw=0.8, ls=":")
        axx.grid(axis="y", color="#eeeeee", lw=0.5)
        axx.set_axisbelow(True)
    axk.set(xlabel="evaluation", ylabel="best noise-free MAE so far (eV)", xlim=(1, N_EVAL))
    axk.set_ylim(top=axk.get_ylim()[1] + 0.06)  # room for the legend above the curves
    full = max(n_used.values())
    short = [f"{LABELS[m]} {k}" for m, k in n_used.items() if k < full]
    note = f"{full} campaigns per strategy" + (" (" + ", ".join(short) + ")" if short else "")
    axk.legend(frameon=False, ncol=2, title=note, handlelength=2.4, columnspacing=1.0, labelspacing=0.3, borderaxespad=0.2)
    part(axk, "a")
    fin = camp[(camp["benchmark"] == "crabnet") & (camp["noise"] == "rank")]
    jit = np.random.default_rng(1)
    shown = [m for m in METHODS if m in set(fin["method"])]
    for j, m in enumerate(shown):
        y = fin.loc[fin["method"] == m, "final_best"].to_numpy()
        axs.plot(j + jit.uniform(-0.18, 0.18, len(y)), y, MARKERS[m], color=COLORS[m], ms=3, alpha=0.6, mec="none")
        se = y.std(ddof=1) / np.sqrt(len(y)) if len(y) > 1 else 0.0
        axs.plot([j - 0.3, j + 0.3], [y.mean()] * 2, color="#191919", lw=1.0)
        axs.plot([j, j], [y.mean() - se, y.mean() + se], color="#191919", lw=1.0)
    axs.set_xticks(range(len(shown)), [LABELS[m] for m in shown], rotation=45, ha="right", rotation_mode="anchor")
    axs.set_ylabel(f"best noise-free MAE after {N_EVAL} (eV)")
    part(axs, "b")
    save(fig, stem)


def fig_mfmo(stem, curves, camp_mf, camp_mo, sum_mo, mo, best, ref, B, ref_mae):
    """(a) multi-fidelity test: noise-free MAE of the recommended set against GPU time;
    (b) multi-objective test: evaluated points and front of the median campaign."""
    plt = pyplot()
    import matplotlib.ticker

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(W_PAPER, 3.45), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.03, wspace=0.02)
    # strategies whose N_SEEDS campaigns are complete; the tables also list the others
    n_mf = camp_mf.groupby("method").size()
    for k, (m, c) in enumerate(curves.groupby("method", sort=False)):
        if n_mf[m] < N_SEEDS:
            continue
        ls = "--" if m == "random" else "-"
        axa.plot(c["gpu_hours"], c["mean"], ls, color=MF_COLORS[m], lw=1.1, label=MF_LABELS[m], marker=MF_MARKERS[m], ms=3.5,
                 markevery=(8 + 6 * k, 40), mec="white", mew=0.4)  # fmt: skip
        axa.fill_between(c["gpu_hours"], c["mean"] - c["se"], c["mean"] + c["se"], color=MF_COLORS[m], alpha=0.15, lw=0)
    axa.axhline(ref_mae, color="#666666", lw=0.8, ls=":")
    # the first recommendations of the BoFire campaigns (up to 0.9 eV) run off the top
    axa.set(xlabel="A100 GPU hours spent", ylabel="noise-free MAE of the\nrecommended set (eV)")
    axa.set(xlim=(0, B / 3600), ylim=(ref_mae - 0.012, ref_mae + 0.208))
    axa.grid(axis="y", color="#eeeeee", lw=0.5)
    axa.set_axisbelow(True)
    axa.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, -0.2), handlelength=2.4, labelspacing=0.3)
    part(axa, "a")
    # fronts as steps in order of increasing runtime (front() sorts by MAE)
    axb.step(10 ** best[::-1, 1], best[::-1, 0], where="post", color="#b3b3b3", lw=2.0, label="best known front")
    hv_mean = sum_mo.set_index("method")["mean"]
    n_mo = camp_mo.groupby("method").size()
    for m in [m for m in MFMO["crabnet_mo"] if n_mo.get(m, 0) == N_SEEDS]:
        cm = camp_mo[camp_mo["method"] == m]
        g = mo[mo["campaign"] == cm.sort_values(["hv_norm", "seed"]).index[(len(cm) - 1) // 2]]  # lower median
        F = front(g[["noise_free", "log10_runtime"]].to_numpy())
        axb.plot(g["noise_free_runtime_s"], g["noise_free"], MF_MARKERS[m], color=MF_COLORS[m], ms=2, alpha=0.35, mec="none")
        ls = "--" if m in ("random", "sobol") else "-"
        axb.step(10 ** F[::-1, 1], F[::-1, 0], ls, where="post", color=MF_COLORS[m], lw=1.1, marker=MF_MARKERS[m], ms=3.5, mec="white",
                 mew=0.4, label=f"{MF_LABELS[m]}, HV {hv_mean[m]:.2f}")  # fmt: skip
    axb.set_xscale("log")
    xlim = (10 ** best[:, 1].min() / 1.15, 10 ** ref[1])
    axb.set(xlim=xlim, ylim=(best[:, 0].min() - 0.01, ref[0]))
    axb.set_xticks([t for t in (10, 20, 50, 100, 200, 500, 1000) if xlim[0] <= t <= xlim[1]])
    axb.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axb.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axb.set(xlabel="A100 runtime (s)", ylabel="MAE (eV)")
    axb.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, -0.2), handlelength=2.4, labelspacing=0.3)
    part(axb, "b")
    save(fig, stem)


# ------------------------------------------------------------------------ driver
def campaign_keys(benches, methods=METHODS, seeds=range(N_SEEDS), first_noise_only=False):
    keys = []
    for bench in benches:
        noises = BENCHMARKS[bench]["noise"]
        for noise in noises[1:2] if first_noise_only else noises:
            keys += [f"{bench}/{noise}/{m}/{s}" for m in methods for s in seeds]
    return keys


def results():
    rows = []
    for f in sorted((BENCH_DIR / "results").glob("task_*.jsonl")):
        rows += read_log(f)
    return rows


def finished(rows):
    return {r["campaign"] for r in rows if r.get("done")}


def mark_failed(key, log_path, error):
    """End a campaign whose library call raised: it is scored by what it found."""
    mine = [r for r in read_log(log_path) if r.get("campaign") == key and "iteration" in r]
    attempt = max([r["attempt"] for r in mine] + [0])
    n = len({r["iteration"] for r in mine if r["attempt"] == attempt})
    row = {"campaign": key, "attempt": attempt, "done": True, "failed": True, "n": n, "error": error[:500]}
    with open(log_path, "a") as f:
        f.write(json.dumps(row) + "\n")
    return n


manifest_file = BENCH_DIR / "manifest.json"
manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {"tasks": []}

if mode == "campaign":
    bench, noise, method, seed, out = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
    key = f"{bench}/{noise}/{method}/{seed}"
    run = run_mfmo if bench in MFMO else run_campaign
    print(run(bench, noise, method, seed, out, [r for r in read_log(out) if r["campaign"] == key]))

elif mode == "worker":
    task = int(sys.argv[2])
    log_path = BENCH_DIR / "results" / f"task_{task:04d}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    previous = read_log(log_path)
    complete = finished(previous)
    for key in manifest["tasks"][task]:
        if key in complete:
            continue
        if time.time() - T_START > TIME_LIMIT - 120:
            print("out of time before", key)
            sys.exit(3)
        t = time.perf_counter()
        if key.endswith("/reference"):
            reference(key.split("/")[0], log_path)
            status = "done"
        else:
            bench, noise, method, seed = key.split("/")
            try:
                run = run_mfmo if bench in MFMO else run_campaign
                status = run(bench, noise, method, int(seed), log_path, [r for r in previous if r["campaign"] == key])
            except (OSError, json.JSONDecodeError, MemoryError):
                raise  # infrastructure (Olympus bridge, disk, memory): the task fails and submit resends it
            except Exception as e:  # the method itself failed, e.g. a GP that cannot be fit
                n = mark_failed(key, log_path, f"{type(e).__name__}: {e}")
                status = f"failed after {n} evaluations ({type(e).__name__})"
        print(key, status, f"{time.perf_counter() - t:.1f} s", flush=True)
        if status == "paused":
            sys.exit(3)  # the job script requeues the task

elif mode == "mark_failed":
    # mark_failed TASK KEY MESSAGE: record a method failure that stopped a worker
    task, key, message = int(sys.argv[2]), sys.argv[3], sys.argv[4]
    print(key, "failed after", mark_failed(key, BENCH_DIR / "results" / f"task_{task:04d}.jsonl", message), "evaluations")

elif mode == "manifest":
    # tasks are only ever appended, so a task id keeps its campaigns
    phase = sys.argv[2]
    listed = {k for t in manifest["tasks"] for k in t}
    non_crabnet = [b for b in BENCHMARKS if b != "crabnet"]
    benches = ["crabnet"] if phase == "crabnet" else non_crabnet
    new = []
    if phase in ("timing", "crabnet"):
        new += [[f"{b}/reference"] for b in benches]
        new += [[k] for k in campaign_keys(benches, MODEL_BASED, [0], first_noise_only=True)]
        new += [campaign_keys([b], METHODS[:5]) for b in benches]  # fast methods, one task each
    mfmo_bo = [f"{t}/rank/{m}" for t, ms in MFMO.items() for m in ms if m in MFMO_MODEL_BASED]
    if phase == "mfmo_timing":
        # seed 0 of each BoFire method, one task each; each fast method's 20 seeds in one task
        new += [[f"{c}/0"] for c in mfmo_bo]
        new += [[f"{t}/rank/{m}/{s}" for s in range(N_SEEDS)] for t, ms in MFMO.items() for m in ms if m not in MFMO_MODEL_BASED]
    if phase in ("full", "crabnet_full", "mfmo_full"):
        benches = ["crabnet"] if phase == "crabnet_full" else non_crabnet
        timing = json.loads((BENCH_DIR / "timing.json").read_text())  # seconds per campaign
        keys = campaign_keys(benches, MODEL_BASED)
        if phase == "mfmo_full":
            keys = [f"{c}/{s}" for c in mfmo_bo for s in range(N_SEEDS)]
        todo = [k for k in keys if k not in listed]
        budget = float(os.environ.get("TASK_BUDGET_S", "2400"))
        tasks, current, used = [], [], 0.0
        def est_s(k):
            return timing.get("/".join(k.split("/")[i] for i in (0, 2)), 3600.0)

        for k in sorted(todo, key=est_s):
            est = est_s(k)
            if current and used + est > budget:
                tasks.append(current)
                current, used = [], 0.0
            current.append(k)
            used += est
        new += tasks + ([current] if current else [])
    new = [[k for k in t if k not in listed] for t in new]
    manifest["tasks"] += [t for t in new if t]
    manifest_file.write_text(json.dumps(manifest, indent=0))
    print(f"{len([t for t in new if t])} new tasks, {len(manifest['tasks'])} in total")

elif mode == "timing":
    # seconds per model-based campaign, from the seed-0 campaigns of the timing phase;
    # unfinished ones are extrapolated from their BO iterations (cost grows with n)
    rows = results()
    complete = finished(rows)
    rows = [r for r in rows if "iteration" in r]
    present = {r["campaign"].split("/")[0] for r in rows}
    timing = {}
    for test in [t for t in MFMO if t in present]:
        for method in [m for m in MFMO[test] if m in MFMO_MODEL_BASED]:
            key = f"{test}/rank/{method}/0"
            r = [x for x in rows if x["campaign"] == key]
            last = max([x["attempt"] for x in r] + [0])
            r = sorted((x for x in r if x["attempt"] == last), key=lambda x: x["iteration"])
            if key in complete:
                timing[f"{test}/{method}"] = r[-1]["wall_time_s"]
            elif len(r) > N_INIT + 1:
                # BO steps left: to N_EVAL, or to the budget at the mean cost per BO step so far
                per = (r[-1]["wall_time_s"] - r[N_INIT - 1]["wall_time_s"]) / (len(r) - N_INIT)
                left = N_EVAL_MO - len(r)
                if test == "crabnet_mf":
                    cost = (r[-1]["cum_cost_s"] - r[N_INIT - 1]["cum_cost_s"]) / (len(r) - N_INIT)
                    left = max(0.0, mf_budget()["B_s"] * MF_BUDGET_SCALE - r[-1]["cum_cost_s"]) / cost
                    print(key, f"{len(r) + left:.0f} evaluations expected at the budget")
                timing[f"{test}/{method}"] = r[-1]["wall_time_s"] + 1.5 * per * left
            spent = f", {r[-1]['cum_cost_s'] / (mf_budget()['B_s'] * MF_BUDGET_SCALE):.0%} of the budget" if r and test == "crabnet_mf" else ""
            print(key, len(r), f"evaluations{spent},", f"{timing.get(f'{test}/{method}', float('nan')):.0f} s")
    for bench in [b for b in BENCHMARKS if b in present]:
        for method in MODEL_BASED:
            key = f"{bench}/{BENCHMARKS[bench]['noise'][1]}/{method}/0"
            r = sorted((x for x in rows if x["campaign"] == key), key=lambda x: x["iteration"])
            if len(r) == N_EVAL:
                timing[f"{bench}/{method}"] = r[-1]["wall_time_s"]
            elif len(r) > N_INIT + 1:
                per = (r[-1]["wall_time_s"] - r[N_INIT - 1]["wall_time_s"]) / (len(r) - N_INIT)
                timing[f"{bench}/{method}"] = r[N_INIT - 1]["wall_time_s"] + 1.5 * per * (N_EVAL - N_INIT)
            print(key, len(r), "evaluations", round(timing.get(f"{bench}/{method}", float("nan"))), "s")
    (BENCH_DIR / "timing.json").write_text(json.dumps(timing, indent=2))

elif mode == "todo":
    # tasks with unfinished campaigns, minus --exclude (queued), at most --limit, as
    # a Slurm array range string
    args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
    queued = {int(i) for i in args.get("--exclude", "").split(",") if i}
    complete = finished(results())
    ids = [i for i, t in enumerate(manifest["tasks"]) if i not in queued and any(k not in complete for k in t)]
    ids = ids[: int(args.get("--limit", len(ids)))]
    ranges = []
    for i in ids:
        if ranges and ranges[-1][1] == i - 1:
            ranges[-1][1] = i
        else:
            ranges.append([i, i])
    print(",".join(f"{a}-{b}" if b > a else f"{a}" for a, b in ranges))

elif mode == "status":
    rows = results()
    complete = finished(rows)
    keys = [k for t in manifest["tasks"] for k in t if not k.endswith("/reference")]
    df = pd.DataFrame([k.split("/") for k in keys], columns=["benchmark", "noise", "method", "seed"])
    df["done"] = [k in complete for k in keys]
    print(df.pivot_table(index=["benchmark", "noise"], columns="method", values="done", aggfunc="sum").fillna(0).astype(int).to_string())
    print(f"{df['done'].sum()} of {len(df)} campaigns done")

elif mode == "importance":
    # importance OUT_DIR: how many inputs carry the variation of the noise-free CrabNet
    # MAE over the campaigns' search space (feasible uniform sets, train_frac = 1, rank
    # 0.5). First-order share Var(E[y | x_i]) / Var(y) from 20 quantile bins (levels for
    # categorical inputs) on 200,000 sets; total share E[(y - y_i)^2] / (2 Var(y))
    # (Jansen) on 20,000 sets, where y_i redraws x_i from its distribution given the
    # other inputs (uniform within its bounds and the native constraints).
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    b = BENCHMARKS["crabnet"]
    setup("crabnet")

    def f(P):
        return np.concatenate([predict(cache["forest", "crabnet"], [forest_features("crabnet", p, 0.5) for p in P[i : i + 5000]]) for i in range(0, len(P), 5000)])

    rng = np.random.default_rng(0)
    P = [p for _ in range(20) for p in feasible_sample("crabnet", 10_000, rng)]
    y = f(P)
    rows = []
    for k in b["names"]:
        v = np.array([p[k] for p in P])
        if k in b["choices"]:
            group = v
        else:
            group = np.searchsorted(np.quantile(v, np.linspace(0, 1, 21)[1:-1]), v)
        m = pd.Series(y).groupby(group).agg(["mean", "size"])
        rows.append({"input": k, "first_order": float((m["size"] * (m["mean"] - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum())})
    Q = [p for _ in range(2) for p in feasible_sample("crabnet", 10_000, rng)]
    yq = f(Q)
    for r in rows:
        k = r["input"]
        R = [dict(p) for p in Q]
        for p in R:
            if k in b["choices"]:
                p[k] = b["choices"][k][rng.integers(len(b["choices"][k]))]
                continue
            lo, hi = b["floats"][k]
            if k == "betas1":
                hi = p["betas2"]
            elif k == "betas2":
                lo = p["betas1"]
            elif k in ("emb_scaler", "pos_scaler"):
                hi = 1.0 - p["pos_scaler" if k == "emb_scaler" else "emb_scaler"]
            p[k] = rng.uniform(lo, hi)
        r["total"] = float(((yq - f(R)) ** 2).mean() / (2 * yq.var()))
    imp = pd.DataFrame(rows).sort_values("total", ascending=False, ignore_index=True)
    imp.to_csv(out / "importance.csv", index=False)
    info = {"n_first_order": len(P), "n_total": len(Q), "mae_sd": float(y.std()), "first_order_sum": float(imp["first_order"].sum())}
    s = imp["first_order"].sort_values(ascending=False).cumsum()
    info |= {f"inputs_for_{int(q * 100)}pct_by_first_order": int((s < q).sum() + 1) if s.iloc[-1] >= q else None for q in (0.5, 0.8)}
    (out / "importance.json").write_text(json.dumps(info, indent=2))
    print(imp.round(4).to_string(), json.dumps(info, indent=1), sep="\n")

elif mode == "fidelity_agreement":
    # fidelity_agreement OUT_DIR: how well the MAE at each fidelity of the multi-fidelity
    # test (train_frac = 1/9, 1/3, 1) ranks hyperparameter sets by their noise-free MAE
    # at train_frac = 1, over 20,000 feasible uniform random sets and among the best
    # tenth of them at train_frac = 1. Spearman correlation of the noise-free values and
    # of the observed values (one rank-noise draw per set and fidelity, as the optimizers
    # saw them), share of the best tenth at the fidelity that is also in the best tenth
    # at train_frac = 1, noise size, and median cost relative to train_frac = 1.
    from scipy.stats import spearmanr

    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    P = feasible_sample("crabnet", 20_000, np.random.default_rng(0))
    v = {}
    for j, (name, tf) in enumerate(FIDELITY.items()):
        parts = []
        for i in range(0, len(P), 5000):
            Q = P[i : i + 5000]
            parts.append(crabnet_pair(Q, [tf] * len(Q), [(j, i + k) for k in range(len(Q))]))
        v[name] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    full = v["1"]["noise_free"]
    top = full <= np.quantile(full, 0.1)
    rows = []
    for name in FIDELITY:
        x = v[name]
        r = {"train_frac": name, "cost_ratio_median": float(np.median(x["noise_free_runtime_s"] / v["1"]["noise_free_runtime_s"]))}
        r |= {"noise_rms_all": float(np.sqrt(np.mean((x["observed"] - x["noise_free"]) ** 2)))}
        r |= {"noise_rms_best_tenth": float(np.sqrt(np.mean((x["observed"][top] - x["noise_free"][top]) ** 2)))}
        for kind in ("noise_free", "observed"):
            r |= {f"spearman_all_{kind}": float(spearmanr(x[kind], full)[0]), f"spearman_best_tenth_{kind}": float(spearmanr(x[kind][top], full[top])[0])}
            r |= {f"best_tenth_overlap_{kind}": float((top & (x[kind] <= np.quantile(x[kind], 0.1))).sum() / top.sum())}
        rows.append(r)
    agree = pd.DataFrame(rows)
    agree.to_csv(out / "fidelity_agreement.csv", index=False, float_format="%.4g")
    info = {"n_sets": len(P), "best_tenth_threshold_mae_eV": float(np.quantile(full, 0.1)), "mae_sd_all_train_frac_1": float(full.std())}
    info |= {"mae_sd_best_tenth_train_frac_1": float(full[top].std())}
    (out / "fidelity_agreement.json").write_text(json.dumps(info, indent=2))
    print(agree.round(3).to_string(), json.dumps(info, indent=1), sep="\n")

elif mode == "collect":
    # Score every finished campaign by its best noise-free value and put all
    # benchmarks on one scale: gain over random search,
    #   g = (R - y) / (R - y*),
    # with y the best noise-free value after N_EVAL evaluations (as a loss, so
    # maximized objectives are negated), R the median of random search on the same
    # benchmark and y* the best value known for it (best of the study, a 16,384-point
    # Sobol sample, the emulated dataset points and the known optimum). g = 0 is the
    # median random campaign and g = 1 reaches the reference.
    from scipy import stats

    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rows = results()
    complete = finished(rows)
    # a campaign whose method raised ends at its failure (mark_failed); it keeps the
    # evaluations of that attempt up to the failure and its best value is carried to N_EVAL
    failed = {r["campaign"]: r for r in rows if r.get("failed")}
    refs = {r["campaign"].split("/")[0]: r for r in rows if "best_noise_free" in r}
    ev = pd.DataFrame([r for r in rows if "iteration" in r and r["campaign"] in complete])
    ev = ev[ev["attempt"] == ev.groupby("campaign")["attempt"].transform("max")]
    ev = ev.drop_duplicates(["campaign", "iteration"]).sort_values(["campaign", "iteration"], ignore_index=True)
    cut = ev["campaign"].map({k: r["n"] for k, r in failed.items()}).fillna(N_EVAL)
    ev = ev[ev["iteration"] <= cut].reset_index(drop=True)
    cols = ["campaign", "attempt", "iteration", "observed", "noise_free", "wall_time_s", "violation"]
    packed = ev[cols].assign(params=ev["params"].map(json.dumps))
    packed[["benchmark", "noise", "method", "seed"]] = packed.pop("campaign").str.split("/", expand=True)
    packed = packed[["benchmark", "noise", "method", "seed"] + cols[1:] + ["params"]]
    packed.to_csv(out / "evaluations.csv.gz", index=False)
    fill = []
    for key, last in ev.groupby("campaign").tail(1).set_index("campaign").iterrows():
        if key in failed:
            fill += [{"campaign": key, "attempt": last["attempt"], "iteration": i, "wall_time_s": last["wall_time_s"]} for i in range(int(last["iteration"]) + 1, N_EVAL + 1)]
    if fill:
        ev = pd.concat([ev, pd.DataFrame(fill)], ignore_index=True).sort_values(["campaign", "iteration"], ignore_index=True)
    ev[["benchmark", "noise", "method", "seed"]] = ev["campaign"].str.split("/", expand=True)
    ev["seed"] = ev["seed"].astype(int)
    sign = ev["benchmark"].map({b: 1.0 if s["minimize"] else -1.0 for b, s in BENCHMARKS.items()})
    ev["loss"] = sign * ev["noise_free"]
    ev["best_loss"] = ev["loss"].fillna(np.inf).groupby(ev["campaign"]).cummin().replace(np.inf, np.nan)
    # noise-free value of the point a user would pick: the best observed so far
    obs = (sign * ev["observed"]).fillna(np.inf).to_numpy()
    pick = np.arange(len(ev))
    for i in range(1, len(ev)):
        same = ev["campaign"].iat[i] == ev["campaign"].iat[i - 1]
        pick[i] = pick[i - 1] if same and obs[pick[i - 1]] <= obs[i] else i
    ev["incumbent_loss"] = ev["loss"].to_numpy()[pick]

    camp = ev[ev["iteration"] == N_EVAL].copy()
    # CrabNet: the surrogate at every deposited v2 hyperparameter set (train_frac = 1,
    # rank 0.5) is one more reference candidate; the best measured set mean (sets run
    # at train_frac >= 0.99) is reported next to it
    data_ref = {}
    crab_data = Path(os.environ.get("CRABNET_DATA", "none"))
    if crab_data.exists() and "crabnet" in set(camp["benchmark"]):
        d = pd.read_parquet(crab_data)
        sets = d.groupby("set_id").first()
        P = [{k: float(r[k]) for k in CRABNET} | {"bias": str(bool(r["bias"])), "criterion": r["criterion"], "elem_prop": r["elem_prop"]} for _, r in sets.iterrows()]
        P = [p for p in P if violation("crabnet", p) <= 1e-9]
        setup("crabnet")
        X = [forest_features("crabnet", p, 0.5) for p in P]
        clean = np.concatenate([predict(cache["forest", "crabnet"], X[i : i + 4096]) for i in range(0, len(X), 4096)])
        data_ref = {"dataset_emulated_best": float(clean.min()), "dataset_sets": len(P)}
        data_ref["dataset_measured_best"] = float(d[d["train_frac"] >= 0.99].groupby("set_id")["mae"].mean().min())
    ref_rows, ref_loss = [], {}
    for b in [b for b in BENCHMARKS if b in set(camp["benchmark"])]:
        s = 1.0 if BENCHMARKS[b]["minimize"] else -1.0
        info = refs.get(b, {}).get("info", {})
        cand = {"study_best": ev.loc[ev["benchmark"] == b, "loss"].min()}
        if b in refs:
            cand["sobol_16384_best"] = s * refs[b]["best_noise_free"]
        if "known_optimum" in info:
            cand["known_optimum"] = s * info["known_optimum"]
        if "dataset_emulated" in info:
            cand["dataset_emulated_best"] = min(s * v for v in info["dataset_emulated"])
        if b == "crabnet" and data_ref:
            cand["dataset_emulated_best"] = data_ref["dataset_emulated_best"]
        ref_loss[b] = min(cand.values())
        row = {"benchmark": b, "direction": "minimize" if s > 0 else "maximize"}
        row |= {k: s * v for k, v in cand.items()} | {"reference": s * ref_loss[b]}
        row["random_median"] = s * camp.loc[(camp["benchmark"] == b) & (camp["method"] == "random"), "best_loss"].median()
        if "dataset_measured" in info:
            row["dataset_measured_best"] = s * min(s * v for v in info["dataset_measured"])
        if b == "crabnet" and data_ref:
            row["dataset_measured_best"] = data_ref["dataset_measured_best"]
        row["sobol_sd"] = refs.get(b, {}).get("sobol_std")
        for nz in BENCHMARKS[b]["noise"][1:]:
            row[f"noise_rms_{nz}"] = refs.get(b, {}).get(f"noise_rms_{nz}")
        ref_rows.append(row)
    references = pd.DataFrame(ref_rows)
    references.to_csv(out / "references.csv", index=False)

    R = camp[camp["method"] == "random"].groupby(["benchmark", "noise"])["best_loss"].median()
    key = list(zip(camp["benchmark"], camp["noise"]))
    camp["R"] = [R.get(k, np.nan) for k in key]
    camp["y_ref"] = camp["benchmark"].map(ref_loss)
    camp["gain"] = (camp["R"] - camp["best_loss"]) / (camp["R"] - camp["y_ref"])
    camp["gain_incumbent"] = (camp["R"] - camp["incumbent_loss"]) / (camp["R"] - camp["y_ref"])
    camp["final_best"] = camp["best_loss"] * camp["benchmark"].map({b: 1.0 if s["minimize"] else -1.0 for b, s in BENCHMARKS.items()})
    camp["failed_after"] = camp["campaign"].map({k: r["n"] for k, r in failed.items()})
    camp["error"] = camp["campaign"].map({k: r["error"] for k, r in failed.items()})
    keep = ["benchmark", "noise", "method", "seed", "final_best", "best_loss", "incumbent_loss", "gain", "gain_incumbent", "wall_time_s", "failed_after", "error"]
    camp[keep].to_csv(out / "campaigns.csv", index=False)

    # rankings: bootstrap over campaigns within each method (2,000 resamples)
    rng = np.random.default_rng(0)
    B = 2000
    rank_rows, boot = [], {}
    for (b, nz), grp in camp.groupby(["benchmark", "noise"], sort=False):
        methods = [m for m in METHODS if m in set(grp["method"])]
        G = [grp.loc[grp["method"] == m, "gain"].to_numpy() for m in methods]
        means = np.column_stack([g[rng.integers(0, len(g), (B, len(g)))].mean(axis=1) for g in G])
        ranks = (-means).argsort(axis=1).argsort(axis=1) + 1
        point = stats.rankdata([-g.mean() for g in G])
        boot[b, nz] = dict(zip(methods, means.T))
        for j, m in enumerate(methods):
            r = {"benchmark": b, "noise": nz, "method": m, "n_campaigns": len(G[j]), "gain_mean": G[j].mean()}
            r |= {"gain_ci_lo": np.percentile(means[:, j], 2.5), "gain_ci_hi": np.percentile(means[:, j], 97.5)}
            r |= {"gain_median": np.median(G[j]), "rank": point[j], "rank_ci_lo": np.percentile(ranks[:, j], 2.5)}
            r |= {"rank_ci_hi": np.percentile(ranks[:, j], 97.5), "p_rank_1": (ranks[:, j] == 1).mean()}
            fb = grp.loc[grp["method"] == m, "final_best"]
            r |= {"final_best_mean": fb.mean(), "final_best_sd": fb.std(ddof=1), "final_best_median": fb.median()}
            r["gain_incumbent_mean"] = grp.loc[grp["method"] == m, "gain_incumbent"].mean()
            r["wall_time_s_median"] = grp.loc[grp["method"] == m, "wall_time_s"].median()
            rank_rows.append(r)
    rankings = pd.DataFrame(rank_rows)
    rankings.to_csv(out / "rankings.csv", index=False)

    # how well each benchmark separates the methods: share of the variance of g
    # explained by the method (eta squared), its rank-based counterpart (epsilon
    # squared = H / (n - 1) from the Kruskal-Wallis H, robust to the long tails of g),
    # Kruskal-Wallis p, and the number of the 28 method pairs that differ
    # (Mann-Whitney U, Holm-adjusted p < 0.05)
    sep_rows = []
    for (b, nz), grp in camp.groupby(["benchmark", "noise"], sort=False):
        G = [grp.loc[grp["method"] == m, "gain"].to_numpy() for m in METHODS if m in set(grp["method"])]
        allg = np.concatenate(G)
        eta2 = sum(len(g) * (g.mean() - allg.mean()) ** 2 for g in G) / ((allg - allg.mean()) ** 2).sum()
        p = sorted(stats.mannwhitneyu(G[i], G[j]).pvalue for i in range(len(G)) for j in range(i + 1, len(G)))
        holm = np.maximum.accumulate([min(1.0, (len(p) - k) * pk) for k, pk in enumerate(p)])
        kw = stats.kruskal(*G)
        sep_rows.append(
            {"benchmark": b, "noise": nz, "eta_squared": eta2, "epsilon_squared": kw.statistic / (len(allg) - 1), "kruskal_p": kw.pvalue}
            | {"pairs_different": int((holm < 0.05).sum()), "pairs": len(p)}
            | {"spread_of_method_means": max(g.mean() for g in G) - min(g.mean() for g in G)}
        )
    separation = pd.DataFrame(sep_rows)
    separation.to_csv(out / "separation.csv", index=False)

    # agreement of the method rankings between benchmarks, with and without noise
    # (each benchmark's own noise model; rank noise for CrabNet)
    agree_rows, W = [], {}
    for cond in ("noisy", "none"):
        pick_noise = {b: ("none" if cond == "none" else BENCHMARKS[b]["noise"][1]) for b in BENCHMARKS}
        benches = [b for b in BENCHMARKS if (b, pick_noise[b]) in boot]
        if len(benches) < 2:
            continue
        common = [m for m in METHODS if all(m in boot[b, pick_noise[b]] for b in benches)]
        M = np.array([[boot[b, pick_noise[b]][m].mean() for m in common] for b in benches])
        Mb = np.stack([np.column_stack([boot[b, pick_noise[b]][m] for m in common]) for b in benches])  # (n_bench, B, n_methods)
        for i, a in enumerate(benches):
            for j, c in enumerate(benches):
                if j <= i:
                    continue
                rho_b = [stats.spearmanr(Mb[i, k], Mb[j, k])[0] for k in range(0, B, 4)]
                agree_rows.append(
                    {"condition": cond, "benchmark_a": a, "benchmark_b": c, "spearman": stats.spearmanr(M[i], M[j])[0]}
                    | {"ci_lo": np.nanpercentile(rho_b, 2.5), "ci_hi": np.nanpercentile(rho_b, 97.5)}
                )
        ranks = np.array([stats.rankdata(-row) for row in M])
        m_, n_ = ranks.shape
        Wb = []
        for k in range(0, B, 4):
            rk = np.array([stats.rankdata(-Mb[i, k]) for i in range(m_)])
            Wb.append(12 * ((rk.sum(0) - rk.sum(0).mean()) ** 2).sum() / (m_**2 * (n_**3 - n_)))
        w = 12 * ((ranks.sum(0) - ranks.sum(0).mean()) ** 2).sum() / (m_**2 * (n_**3 - n_))
        W[cond] = {"kendall_w": w, "ci": np.percentile(Wb, [2.5, 97.5]).tolist(), "benchmarks": benches, "methods": common}
        others = [b for b in benches if b != "crabnet"]
        if "crabnet" in benches and len(others) > 1:
            Mo = M[[benches.index(b) for b in others]]
            ro = np.array([stats.rankdata(-row) for row in Mo])
            W[cond]["kendall_w_without_crabnet"] = 12 * ((ro.sum(0) - ro.sum(0).mean()) ** 2).sum() / (len(others) ** 2 * (n_**3 - n_))
            W[cond]["spearman_crabnet_vs_consensus_of_others"] = stats.spearmanr(M[benches.index("crabnet")], -ro.mean(0))[0]
    agreement = pd.DataFrame(agree_rows)
    agreement.to_csv(out / "agreement.csv", index=False)

    # effect of noise on g, paired by seed (a seed starts the same initial design with
    # and without noise), scored by noise-free values: the best point evaluated
    # ("difference") and the point a user would pick, the best observed one
    # ("difference_incumbent"). The four designs evaluate the same points whatever
    # the noise, so only the second score can change for them.
    noise_rows, rank_change = [], {}
    g_tab = camp.set_index(["benchmark", "noise", "method", "seed"])[["gain", "gain_incumbent"]].sort_index()
    for b in BENCHMARKS:
        for nz in BENCHMARKS[b]["noise"][1:]:
            for base in ["none"] + (["gauss"] if b == "crabnet" and nz == "rank" else []):
                means = {}
                for m in METHODS:
                    try:
                        g1, g0 = g_tab.loc[(b, nz, m)], g_tab.loc[(b, base, m)]
                    except KeyError:
                        continue
                    seeds = g1.index.intersection(g0.index)
                    if len(seeds) < 2:
                        continue
                    row = {"benchmark": b, "noise": nz, "baseline": base, "method": m, "n_pairs": len(seeds)}
                    for col, tag in (("gain", ""), ("gain_incumbent", "_incumbent")):
                        d = (g1.loc[seeds, col] - g0.loc[seeds, col]).to_numpy()
                        db = d[rng.integers(0, len(d), (B, len(d)))].mean(axis=1)
                        row |= {f"gain_noise{tag}": g1.loc[seeds, col].mean(), f"gain_baseline{tag}": g0.loc[seeds, col].mean()}
                        row |= {f"difference{tag}": d.mean(), f"ci_lo{tag}": np.percentile(db, 2.5), f"ci_hi{tag}": np.percentile(db, 97.5)}
                        row[f"wilcoxon_p{tag}"] = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                    means[m] = (row["gain_noise"], row["gain_baseline"])
                    noise_rows.append(row)
                if len(means) > 2:
                    a, c = np.array(list(means.values())).T
                    rank_change[f"{b}/{nz}_vs_{base}"] = {"spearman": stats.spearmanr(a, c)[0], "methods": list(means)}
    noise_effect = pd.DataFrame(noise_rows)
    noise_effect.to_csv(out / "noise_effect.csv", index=False)

    summary = {
        "budget": N_EVAL,
        "initial_points_model_based": N_INIT,
        "campaigns": int(len(camp)),
        "campaigns_per_cell": camp.groupby(["benchmark", "noise", "method"]).size().describe().to_dict(),
        "kendall_w": W,
        "failed_campaigns": {k: {"after_evaluations": r["n"], "error": r["error"]} for k, r in sorted(failed.items())},
        "ranking_correlation_noise_vs_baseline": rank_change,
        "gain_definition": "g = (R - y) / (R - y_ref) on losses (maximized objectives negated); R = median best of random search after 50 evaluations on the same benchmark and noise setting, y_ref = best known value (references.csv)",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(rankings.groupby(["benchmark", "noise"]).size().to_string())
    print(json.dumps(W, indent=1, default=float))

    # ------------------------------------------------------------------- figures
    fig_comparison(out / "optimizer_comparison", rankings, agreement, noise_effect)
    fig_convergence(out / "optimizer_convergence", ev, R.to_dict(), ref_loss)
    if "crabnet" in set(camp["benchmark"]):
        fig_crabnet(out / "optimizer_crabnet_convergence", ev, camp, ref_loss)

elif mode == "collect_mfmo":
    # Multi-fidelity: a campaign's score after each evaluation is the noise-free MAE at
    # train_frac = 1 of its recommended set, the set with the lowest observed MAE among
    # its evaluations at the highest train_frac evaluated so far; scored against the GPU
    # time spent and at the budget B. best_found_mae is the noise-free MAE at train_frac
    # = 1 of the best set it evaluated at any train_frac (a choice the optimizer cannot
    # make; it shows what the search found). Multi-objective: hypervolume of the
    # noise-free (MAE, log10 runtime) points evaluated, normalized by that of the best
    # known front (non-dominated points of the surrogate at the deposited v2 sets and of
    # every point evaluated in the test); the reference point is the worst values of the
    # deposited sets' front plus 10% of its range, so it does not depend on the
    # campaigns. Intervals: 95% bootstrap over seeds (2,000 resamples, the same resamples
    # for every strategy), paired by seed for differences.
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rows = results()
    complete = finished(rows)
    failed = {r["campaign"]: r for r in rows if r.get("failed")}
    ev = pd.DataFrame([r for r in rows if "iteration" in r and r["campaign"] in complete])
    ev = ev[ev["attempt"] == ev.groupby("campaign")["attempt"].transform("max")]
    ev = ev.drop_duplicates(["campaign", "iteration"]).sort_values(["campaign", "iteration"], ignore_index=True)
    ev[["test", "noise", "method", "seed"]] = ev["campaign"].str.split("/", expand=True)
    ev["seed"] = ev["seed"].astype(int)
    packed = ev.drop(columns=["campaign"]).assign(params=ev["params"].map(json.dumps))
    packed.to_csv(out / "crabnet_mf_mo_evaluations.csv.gz", index=False)
    n_boot = 2000
    boot = lambda n: np.random.default_rng(0).integers(0, n, (n_boot, n))  # same resamples for every strategy
    budget = mf_budget()
    B = budget["B_s"] * MF_BUDGET_SCALE
    # best known noise-free MAE at train_frac = 1 (optimizer comparison on the same surrogate)
    REF_MAE = float(os.environ.get("CRABNET_REF_MAE", "0.3421"))

    def summary(camp, test, col, baselines):
        """Mean and 95% bootstrap interval per method; paired-by-seed differences."""
        table = []
        for m in [m for m in MFMO[test] if m in set(camp["method"])]:
            x = camp[camp["method"] == m].set_index("seed")[col]
            mb = x.to_numpy()[boot(len(x))].mean(axis=1)
            r = {"method": m, "n_campaigns": len(x), "mean": x.mean(), "ci_lo": np.percentile(mb, 2.5)}
            r |= {"ci_hi": np.percentile(mb, 97.5), "median": x.median(), "sd": x.std(ddof=1)}
            for base in baselines:
                y = camp[camp["method"] == base].set_index("seed")[col]
                s = x.index.intersection(y.index)
                if base == m or len(s) < 2:
                    continue
                d = (x[s] - y[s]).to_numpy()
                db = d[boot(len(d))].mean(axis=1)
                r |= {f"minus_{base}": d.mean(), f"minus_{base}_ci_lo": np.percentile(db, 2.5)}
                r |= {f"minus_{base}_ci_hi": np.percentile(db, 97.5), f"minus_{base}_pairs": len(s)}
            table.append(r)
        return pd.DataFrame(table)

    # ----------------------------------------------------------- multi-fidelity
    mf = ev[ev["test"] == "crabnet_mf"].reset_index(drop=True)
    rec, found = [], []
    for _, g in mf.groupby("campaign", sort=False):
        found += np.minimum.accumulate(g["noise_free_full"].to_numpy()).tolist()
        top, best = 0.0, (np.inf, np.nan)
        for tf, y, full in zip(g["train_frac"], g["observed"], g["noise_free_full"]):
            if tf > top:
                top, best = tf, (np.inf, np.nan)
            if tf == top and y < best[0]:
                best = (y, full)
            rec.append(best[1])
    mf["recommended"], mf["best_found"] = rec, found
    agg = {"method": ("method", "first"), "seed": ("seed", "first"), "evaluations": ("iteration", "size")}
    agg |= {"total_cost_s": ("cum_cost_s", "last"), "recommended_mae": ("recommended", "last"), "best_found_mae": ("best_found", "last")}
    agg |= {"wall_time_s": ("wall_time_s", "last")}
    camp_mf = mf.groupby("campaign", sort=False).agg(**agg)
    for name, tf in FIDELITY.items():
        n_tf = mf[mf["train_frac"] == tf].groupby("campaign").size()
        camp_mf[f"evaluations_train_frac_{name.replace('/', '_')}"] = n_tf.reindex(camp_mf.index).fillna(0).astype(int)
    camp_mf["reached_budget"] = camp_mf["total_cost_s"] >= B
    camp_mf["failed_after"] = camp_mf.index.map({k: r["n"] for k, r in failed.items()})
    camp_mf["error"] = camp_mf.index.map({k: r["error"] for k, r in failed.items()})
    camp_mf.to_csv(out / "crabnet_mf_campaigns.csv")
    sum_mf = pd.concat([summary(camp_mf, "crabnet_mf", c, ["bofire", "random"]).assign(score=c) for c in ("recommended_mae", "best_found_mae")])
    sum_mf.to_csv(out / "crabnet_mf_summary.csv", index=False)
    # step function of the recommended score over GPU time, on a grid from 0 to B; a
    # campaign has no value before its first evaluation
    grid = np.linspace(0.0, B, 201)
    curves = []
    for m in [m for m in MFMO["crabnet_mf"] if m in set(mf["method"])]:
        V = []
        for _, g in mf[mf["method"] == m].groupby("campaign"):
            i = np.searchsorted(g["cum_cost_s"].to_numpy(), grid, side="right") - 1
            V.append(np.where(i >= 0, g["recommended"].to_numpy()[np.maximum(i, 0)], np.nan))
        V = np.array(V)
        ok = np.isfinite(V)
        n = ok.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(ok, V, 0.0).sum(axis=0) / n
            se = np.sqrt(np.where(ok, (V - mean) ** 2, 0.0).sum(axis=0) / (n - 1)) / np.sqrt(n)
        curves.append(pd.DataFrame({"method": m, "gpu_s": grid, "gpu_hours": grid / 3600, "mean": mean, "se": se, "campaigns_with_recommendation": n, "campaigns": len(V)}))
    curves = pd.concat(curves, ignore_index=True)
    curves.to_csv(out / "crabnet_mf_curves.csv", index=False)

    # ---------------------------------------------------------- multi-objective
    mo = ev[ev["test"] == "crabnet_mo"].reset_index(drop=True)
    mo["log10_runtime"] = np.log10(mo["noise_free_runtime_s"])

    def hv2(F, ref):
        """Hypervolume dominated by the rows of F (minimized) up to ref."""
        F = F[(F[:, 0] < ref[0]) & (F[:, 1] < ref[1])]
        F = F[np.argsort(F[:, 0])]
        return float(np.sum(np.diff(np.r_[F[:, 0], ref[0]]) * (ref[1] - np.minimum.accumulate(F[:, 1]))))

    d = pd.read_parquet(os.environ["CRABNET_DATA"])
    sets = d.groupby("set_id").first()
    P = [{k: float(r[k]) for k in CRABNET} | {"bias": str(bool(r["bias"])), "criterion": r["criterion"], "elem_prop": r["elem_prop"]} for _, r in sets.iterrows()]
    P = [p for p in P if violation("crabnet", p) <= 1e-9]
    v = crabnet_pair(P, [1.0] * len(P), [(0, 0)] * len(P))
    data_pts = np.column_stack([v["noise_free"], np.log10(v["noise_free_runtime_s"])])
    data_front = front(data_pts)
    ref = data_front.max(axis=0) + 0.1 * (data_front.max(axis=0) - data_front.min(axis=0))
    best = front(np.vstack([data_pts, mo[["noise_free", "log10_runtime"]].to_numpy()]))
    hv_best = hv2(best, ref)
    pd.DataFrame(best, columns=["mae", "log10_runtime_s"]).to_csv(out / "crabnet_mo_best_front.csv", index=False)
    hv_rows = []
    for key, g in mo.groupby("campaign", sort=False):
        F = g[["noise_free", "log10_runtime"]].to_numpy()
        hv_rows += [{"method": g["method"].iat[0], "seed": g["seed"].iat[0], "iteration": k, "hv_norm": hv2(F[:k], ref) / hv_best} for k in range(1, len(F) + 1)]
    hv = pd.DataFrame(hv_rows)
    camp_mo = mo.groupby("campaign", sort=False).agg(method=("method", "first"), seed=("seed", "first"), evaluations=("iteration", "size"), wall_time_s=("wall_time_s", "last"))
    camp_mo["hv_norm"] = hv.groupby(["method", "seed"])["hv_norm"].last().reindex(list(zip(camp_mo["method"], camp_mo["seed"]))).to_numpy()
    camp_mo["front_points"] = [len(front(g[["noise_free", "log10_runtime"]].to_numpy())) for _, g in mo.groupby("campaign", sort=False)]
    camp_mo["failed_after"] = camp_mo.index.map({k: r["n"] for k, r in failed.items()})
    camp_mo["error"] = camp_mo.index.map({k: r["error"] for k, r in failed.items()})
    camp_mo.to_csv(out / "crabnet_mo_campaigns.csv")
    sum_mo = summary(camp_mo, "crabnet_mo", "hv_norm", ["bofire_mobo", "random"])
    sum_mo.to_csv(out / "crabnet_mo_summary.csv", index=False)
    # per evaluation, a failed campaign keeps its last value
    hv_curve = []
    for m, g in hv.groupby("method", sort=False):
        c = g.pivot(index="iteration", columns="seed", values="hv_norm").reindex(range(1, N_EVAL_MO + 1)).ffill()
        hv_curve.append(pd.DataFrame({"method": m, "iteration": c.index, "mean": c.mean(axis=1), "se": c.std(axis=1, ddof=1) / np.sqrt(c.shape[1])}))
    pd.concat(hv_curve, ignore_index=True).to_csv(out / "crabnet_mo_hypervolume_curves.csv", index=False)

    info = {"budget_B_s": B, "budget_B_gpu_hours": B / 3600, "median_runtime_s_train_frac_1": budget["median_runtime_s"]}
    info |= {"reference_mae_eV": REF_MAE, "hv_reference_point": {"mae_eV": ref[0], "log10_runtime_s": ref[1]}}
    info |= {"best_front_hypervolume": hv_best, "best_front_points": len(best), "deposited_sets_feasible": len(P)}
    info |= {"best_front_points_from_deposited_sets": int(sum(any((best == p).all(axis=1)) for p in data_front))}
    info |= {"campaigns": {"crabnet_mf": camp_mf.groupby("method").size().to_dict(), "crabnet_mo": camp_mo.groupby("method").size().to_dict()}}
    info["failed_campaigns"] = {k: {"after_evaluations": r["n"], "error": r["error"]} for k, r in sorted(failed.items())}
    (out / "crabnet_mf_mo.json").write_text(json.dumps(info, indent=2, default=float))
    print(sum_mf.to_string())
    print(sum_mo.to_string())
    print(json.dumps({k: info[k] for k in ("budget_B_s", "median_runtime_s_train_frac_1", "hv_reference_point", "best_front_hypervolume", "best_front_points")}, default=float))

    # ------------------------------------------------------------------- figure
    fig_mfmo(out / "crabnet_mf_mo", curves, camp_mf, camp_mo, sum_mo, mo, best, ref, B, REF_MAE)

elif mode == "plot":
    # Redraw the figures from the committed results into FIG_DIR, under the names the
    # paper uses. The evaluations are scored as in collect: a failed campaign keeps its
    # best value up to N_EVAL.
    res, fig_dir = Path(sys.argv[2]), Path(sys.argv[3])
    camp = pd.read_csv(res / "campaigns.csv")
    sign = {b: 1.0 if s["minimize"] else -1.0 for b, s in BENCHMARKS.items()}
    refs = pd.read_csv(res / "references.csv")
    ref_loss = {b: sign[b] * v for b, v in zip(refs["benchmark"], refs["reference"])}
    R = camp[camp["method"] == "random"].groupby(["benchmark", "noise"])["best_loss"].median().to_dict()
    ev = pd.read_csv(res / "evaluations.csv.gz")
    ev["campaign"] = ev["benchmark"] + "/" + ev["noise"] + "/" + ev["method"] + "/" + ev["seed"].astype(str)
    last = ev.groupby("campaign")["iteration"].max()
    failed = json.loads((res / "summary.json").read_text())["failed_campaigns"]
    fill = [{"campaign": k, "iteration": i} for k in failed for i in range(int(last[k]) + 1, N_EVAL + 1)]
    if fill:
        ev = pd.concat([ev, pd.DataFrame(fill)], ignore_index=True).sort_values(["campaign", "iteration"], ignore_index=True)
    ev[["benchmark", "noise", "method", "seed"]] = ev["campaign"].str.split("/", expand=True)
    ev["seed"] = ev["seed"].astype(int)
    ev["loss"] = ev["benchmark"].map(sign) * ev["noise_free"]
    ev["best_loss"] = ev["loss"].fillna(np.inf).groupby(ev["campaign"]).cummin().replace(np.inf, np.nan)
    fig_comparison(fig_dir / "optimizer_comparison", pd.read_csv(res / "rankings.csv"), pd.read_csv(res / "agreement.csv"),
                   pd.read_csv(res / "noise_effect.csv"))  # fmt: skip
    fig_convergence(fig_dir / "optimizer_convergence", ev, R, ref_loss)
    fig_crabnet(fig_dir / "optimizer_crabnet_convergence", ev, camp, ref_loss)
    mo = pd.read_csv(res / "crabnet_mf_mo_evaluations.csv.gz", usecols=["test", "noise", "method", "seed", "iteration", "noise_free", "noise_free_runtime_s"])
    mo = mo[mo["test"] == "crabnet_mo"].reset_index(drop=True)
    mo["campaign"] = mo["test"] + "/" + mo["noise"] + "/" + mo["method"] + "/" + mo["seed"].astype(str)
    mo["log10_runtime"] = np.log10(mo["noise_free_runtime_s"])
    info = json.loads((res / "crabnet_mf_mo.json").read_text())
    ref = np.array([info["hv_reference_point"]["mae_eV"], info["hv_reference_point"]["log10_runtime_s"]])
    fig_mfmo(fig_dir / "optimizer_crabnet_mf_mo", pd.read_csv(res / "crabnet_mf_curves.csv"), pd.read_csv(res / "crabnet_mf_campaigns.csv", index_col=0),
             pd.read_csv(res / "crabnet_mo_campaigns.csv", index_col=0), pd.read_csv(res / "crabnet_mo_summary.csv"), mo,
             pd.read_csv(res / "crabnet_mo_best_front.csv").to_numpy(), ref, info["budget_B_s"], info["reference_mae_eV"])  # fmt: skip
