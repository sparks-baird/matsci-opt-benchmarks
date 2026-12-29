"""Compare eight optimizers on CrabNet v2, particle packing and Olympus benchmarks.

Every campaign is a single-objective run of 50 evaluations (10 initial points for the
model-based methods), once with the benchmark's own noise model and once without.
Each evaluation logs the value the optimizer saw and the noise-free value, and
campaigns are scored by the noise-free value. Seeds 0 to 19 are shared by all methods,
benchmarks and noise settings. ``optimizer_benchmark_orc.sh`` runs it on BYU ORC.

Benchmarks (``BENCHMARKS``):

- ``crabnet``: CrabNet v2 surrogate MAE (minimize; the random forest refit on the v2
  data, ``surrogates_v2/rf/mae.pkl``) at train_frac = 1 over 20 numeric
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

Usage (from the repository root, ``BENCH_DIR`` holds forests, manifest and results)::

    python optimizer_benchmark.py export PKL KEY FOREST_DIR   # sklearn forest -> .npy
    python optimizer_benchmark.py campaign BENCH NOISE METHOD SEED OUT.jsonl
    python optimizer_benchmark.py worker TASK_ID              # one Slurm array task
    python optimizer_benchmark.py manifest PHASE              # timing | full | crabnet
    python optimizer_benchmark.py timing                      # seconds per campaign
    python optimizer_benchmark.py todo                        # tasks with work left
    python optimizer_benchmark.py status
    python optimizer_benchmark.py collect OUT_DIR             # tables and figures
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
    return {k: np.load(Path(forest_dir) / f"{k}.npy", mmap_mode="r") for k in ARRAYS}


def predict(forest, X):
    """Mean over trees; sklearn compares float32 inputs against thresholds."""
    X = np.asarray(X, dtype=np.float32).astype(np.float64)
    node = np.repeat(np.asarray(forest["roots"])[:, None], len(X), axis=1)
    rows = np.arange(len(X))[None, :]
    while True:
        left = forest["children_left"][node]
        leaf = left < 0
        if leaf.all():
            return forest["value"][node].mean(axis=0)
        feat = np.where(leaf, 0, forest["feature"][node]).astype(np.intp)
        go_left = X[rows, feat] <= forest["threshold"][node]
        node = np.where(leaf, node, np.where(go_left, left, forest["children_right"][node]))


if mode == "export":
    import joblib

    model = joblib.load(sys.argv[2])
    model = model[sys.argv[3]] if isinstance(model, dict) else model
    trees = [e.tree_ for e in model.estimators_]
    roots = np.cumsum([0] + [t.node_count for t in trees])[:-1]
    arrays = {k: [] for k in ARRAYS[:-1]}
    for root, t in zip(roots, trees):
        leaf = t.children_left == -1
        arrays["children_left"].append(np.where(leaf, -1, t.children_left + root))
        arrays["children_right"].append(np.where(leaf, -1, t.children_right + root))
        arrays["feature"].append(t.feature)
        arrays["threshold"].append(t.threshold)
        arrays["value"].append(t.value[:, 0, 0])
    forest_dir = Path(sys.argv[4])
    forest_dir.mkdir(parents=True, exist_ok=True)
    for (k, v), dt in zip(arrays.items(), [np.int32, np.int32, np.int16, np.float64, np.float64]):
        np.save(forest_dir / f"{k}.npy", np.concatenate(v).astype(dt))
    np.save(forest_dir / "roots.npy", roots.astype(np.int64))
    # check the numpy traversal against sklearn between the forest's split thresholds
    split = np.concatenate(arrays["feature"]) >= 0
    feat, thr = np.concatenate(arrays["feature"])[split], np.concatenate(arrays["threshold"])[split]
    lo = np.array([thr[feat == j].min() if (feat == j).any() else 0.0 for j in range(model.n_features_in_)])
    hi = np.array([thr[feat == j].max() if (feat == j).any() else 1.0 for j in range(model.n_features_in_)])
    X = lo + np.random.default_rng(0).uniform(-0.1, 1.1, size=(500, len(lo))) * (hi - lo)
    diff = np.abs(predict(load_forest(forest_dir), X) - model.predict(X)).max()
    info = {"n_trees": len(trees), "n_nodes": int(roots[-1] + trees[-1].node_count)}
    info |= {"n_features": int(model.n_features_in_), "max_abs_diff_to_sklearn": float(diff)}
    info["sklearn_version"] = getattr(model, "_sklearn_version", "unknown")
    (forest_dir / "export.json").write_text(json.dumps(info, indent=2))
    print(info)
    sys.exit()

# --------------------------------------------------------------------- objectives
cache = {}


def forest_features(bench, p, rank):
    if bench == "crabnet":
        # the 27 columns of ~/crabnet_rerun/surrogates_v2/rf/mae.pkl (feature_names_in_)
        x = [float(np.round(p[k])) if k in CRABNET_INTEGER else float(p[k]) for k in CRABNET]
        x += [1.0, p["bias"] == "True", p["criterion"] == "RobustL1"]  # train_frac, bias, use_RobustL1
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
        from pymoo.core.repair import Repair
        from pymoo.optimize import minimize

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

        class BenchmarkProblem(Problem):
            def _evaluate(self, X, out, *args, **kwargs):
                n_left = N_EVAL - len(rows)
                F = evaluate_batch(from_unit(bench, X[:n_left])) if n_left > 0 else []
                out["F"] = np.array(F + [np.inf] * (len(X) - len(F)))

        algorithm = GA(pop_size=10, repair=ConstraintRepair(), eliminate_duplicates=True)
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


manifest_file = BENCH_DIR / "manifest.json"
manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {"tasks": []}

if mode == "campaign":
    bench, noise, method, seed, out = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
    key = f"{bench}/{noise}/{method}/{seed}"
    print(run_campaign(bench, noise, method, seed, out, [r for r in read_log(out) if r["campaign"] == key]))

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
            break
        t = time.perf_counter()
        if key.endswith("/reference"):
            reference(key.split("/")[0], log_path)
            status = "done"
        else:
            bench, noise, method, seed = key.split("/")
            status = run_campaign(bench, noise, method, int(seed), log_path, [r for r in previous if r["campaign"] == key])
        print(key, status, f"{time.perf_counter() - t:.1f} s", flush=True)
        if status == "paused":
            break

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
    if phase in ("full", "crabnet_full"):
        benches = ["crabnet"] if phase == "crabnet_full" else non_crabnet
        timing = json.loads((BENCH_DIR / "timing.json").read_text())  # seconds per campaign
        todo = [k for k in campaign_keys(benches, MODEL_BASED) if k not in listed]
        budget = float(os.environ.get("TASK_BUDGET_S", "2400"))
        tasks, current, used = [], [], 0.0
        for k in sorted(todo, key=lambda k: timing["/".join(k.split("/")[i] for i in (0, 2))]):
            est = timing["/".join(k.split("/")[i] for i in (0, 2))]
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
    rows = [r for r in results() if "iteration" in r]
    timing = {}
    for bench in BENCHMARKS:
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
