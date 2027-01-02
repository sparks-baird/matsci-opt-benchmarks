"""Independent check of the Supplementary Information numbers and of the paper and letter.

Part 1 recomputes key numbers from the data by routes that differ from ``make_si.py``
(sets linked to version 1 rows through the ``v1_row`` column instead of hashed
hyperparameters, the unseen points from a binomial model instead of the observed share,
nearest neighbours with a k-d tree, correlations with SciPy) and compares them with
``si/values.json``. Part 2 checks that the numbers the manuscript and the response letter
state agree with ``si/values.json`` at the precision they are given.

Run from the repository root after ``make_si.py``::

    python reports/crabnet_hyperparameter_immi/revision/check_si_numbers.py
"""
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
from scipy.stats import qmc

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
SIV = json.loads((HERE / "si/values.json").read_text())
MS = (HERE / "manuscript.tex").read_text()
LET = (HERE / "revision/response-to-reviewers.tex").read_text()
rows = []


def si(key):
    """Numeric value of an SI value string such as '41,548', '83.4\\%' or '$-$0.018'."""
    return float(SIV[key].replace("$-$", "-").replace("\\%", "").replace(",", ""))


def agree(label, ours, key, tol):
    rows.append(("data", label, f"{ours:.6g}", SIV[key], abs(ours - si(key)) <= tol))


def stated(label, key, fmt, *docs):
    """The SI value, formatted as the text gives it, must appear in each document."""
    text = fmt.format(si(key))
    for name, doc in docs:
        rows.append((name, label, text, SIV[key], text in doc))


# %% Part 1: recompute from the data
v2 = pd.read_parquet(ROOT / "data/processed/crabnet_hyperparameter/crabnet_hyperparameter_v2.parquet")
path = Path("~/.cache/crabnet_si/v1/sobol_regression.csv").expanduser()
if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve("https://zenodo.org/records/7694268/files/sobol_regression.csv?download=1", path)
assert hashlib.md5(path.read_bytes()).hexdigest() == "93aed0708e992c908386195bf4e1fafb"
v1 = pd.read_csv(path, low_memory=False)

agree("version 1 runs", len(v1), "v1_all_runs", 0)
agree("version 2 sets", v2["set_id"].nunique(), "v2_sets", 0)
size = v1.groupby(v1["session_id"].str[:8]).size().sort_values()
A_runs, B_runs = size.iloc[-2], size.iloc[-1]  # the two production sessions are the largest
agree("session A runs", A_runs, "v1A_runs", 0)
agree("session B runs", B_runs, "v1B_runs", 0)
link = v1.loc[v2["v1_row"].to_numpy(), "session_id"].str[:8].to_numpy()
ses = {size.index[-2]: "A", size.index[-1]: "B"}
per = pd.crosstab(v2["set_id"], pd.Series([ses.get(s_, "test") for s_ in link], name="session"))
a_done = per["A"] > 0
agree("points with A and B runs", int((a_done & (per["B"] > 0)).sum()), "v1_both", 0)
agree("points with B runs only", int((~a_done & (per["B"] > 0)).sum()), "v1_b_only", 0)
pB = per.loc[a_done, "B"].mean() / 4  # four B runs per point
D = len(per)
for _ in range(50):  # a point is unseen if its A run and all four B runs failed
    D = len(per) / (1 - (1 - a_done.sum() / D) * (1 - pB) ** 4)
agree("scheduled points (binomial model)", D, "v1_D", 2)
agree("completed share of scheduled runs (%)", 100 * (A_runs + B_runs) / (5 * D), "v1_done", 0.05)
agree("generated points never scheduled", 2**16 - D, "v1_dropped", 2)
m = 2**16
agree("points kept by 4-character keys (expected)", m * (1 - (1 - 1 / m) ** m), "kept_expected", 0.5)
bounds = {
    "N": (1, 10), "alpha": (0, 1), "d_model": (100, 1024), "dim_feedforward": (1024, 4096), "dropout": (0, 1),
    "emb_scaler": (0, 1), "eps": (1e-7, 1e-4), "epochs_step": (5, 20), "fudge": (0, 0.1), "heads": (1, 10),
    "k": (2, 10), "lr": (1e-4, 6e-3), "pe_resolution": (2500, 10000), "ple_resolution": (2500, 10000),
    "pos_scaler": (0, 1), "weight_decay": (0, 1), "batch_size": (32, 256), "out_hidden4": (32, 512),
    "betas1": (0.5, 0.9999), "betas2": (0.5, 0.9999), "train_frac": (0.01, 1),
}  # fmt: skip
names = list(bounds)
lo, hi = np.array([bounds[n] for n in names], float).T
sets = v2.drop_duplicates("set_id")[names].to_numpy(float)
U = (sets - lo) / (hi - lo)
agree("median nearest-neighbour distance", np.median(cKDTree(U).query(U, k=2)[0][:, 1]), "nn_deposited_median", 0.0005)
raw = qmc.Sobol(len(names), seed=0).random(2**18)
ok = (raw[:, names.index("betas1")] <= raw[:, names.index("betas2")]) & (
    raw[:, names.index("emb_scaler")] + raw[:, names.index("pos_scaler")] <= 1
)
agree("acceptance of the two constraints", ok.mean(), "acceptance", 0.0005)
ref = raw[ok][: 2**16]
INT = ["N", "d_model", "dim_feedforward", "epochs_step", "heads", "k", "pe_resolution", "ple_resolution", "batch_size", "out_hidden4"]
is_int = [n in INT for n in names]
ref_native = lo + ref * (hi - lo)
ref_native[:, is_int] = np.round(ref_native[:, is_int])
R = (ref_native - lo) / (hi - lo)
ks = [stats.ks_2samp(U[:, j], R[:, j]).statistic for j in range(len(names))]
agree("median KS, sets against Sobol", np.median(ks), "mg_dr_median", 0.0005)
agree("largest KS, sets against Sobol", max(ks), "mg_dr_max", 0.0005)
rho = stats.spearmanr(U).statistic
pairs = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))
         if {names[i], names[j]} not in ({"betas1", "betas2"}, {"emb_scaler", "pos_scaler"})]  # fmt: skip
r_ = np.array([abs(rho[i, j]) for i, j in pairs])
agree("largest |rho| between unconstrained inputs", r_.max(), "inp_sets_max", 0.0005)
agree("unconstrained pairs with |rho| > 0.05", int((r_ > 0.05).sum()), "inp_sets_n05", 0)
ct = pd.read_csv(HERE / "figures/constraint_duck_test_metrics.csv")
mp = ct[ct["family"] == "MP"]["n_eff"]
agree("MP effective inputs, lowest", mp.min(), "ct_mp_neff_lo", 0.05)
agree("MP effective inputs, highest", mp.max(), "ct_mp_neff_hi", 0.05)
a100 = v2[v2["gpu"].str.contains("A100")]
agree("A100 runs", len(a100), "v2_a100", 0)
agree("version 2 runs", len(v2), "v2_runs", 0)

# %% Part 2: the numbers the manuscript (ms) and the letter state
ms, let = ("manuscript", MS), ("letter", LET)
stated("runs of version 1", "v1_all_runs", "{:,.0f}", ms)
stated("scheduled points", "v1_D", "{:,.0f}", ms, let)
stated("completed share of scheduled runs", "v1_done", "{:.1f}\\%", ms, let)
stated("scheduled points without a run", "v1_unseen", "an estimated {:.0f}", ms)
stated("generated points never scheduled", "v1_dropped", "{:,.0f}", ms)
stated("Ax draw limit", "max_draws", "{:,.0f} draws", ms, let)
stated("median KS, sets against Sobol", "mg_dr_median", "{:.3f}", ms, let)
stated("median KS, regenerated chain against Sobol", "mg_cr_median", "{:.3f}", let)
stated("largest |rho| between inputs", "inp_sets_max", "up to {:.2f}", ms, let)
stated("largest |rho| between inputs, Sobol", "inp_sobol_max", "against {:.2f}", ms, let)
stated("MP effective inputs, lowest", "ct_mp_neff_lo", "{:.0f} to", ms)
stated("MP effective inputs, highest", "ct_mp_neff_hi", "to {:.0f} effective", ms)
stated("effective inputs of MAE under the constraint", "ct_sum_mae_neff", "{:.1f} effective inputs", ms)
stated("alpha share of MAE importance", "ct_sum_mae_top", "{:.0f}\\%", ms)
stated("lowest runtime predicted on seconds", "sec_min_19", "${:.0f}$~s", ms)
stated("held-out runtime error, log model", "cv_runtime_mae", "{:.1f}~s", ms)
stated("held-out runtime error, seconds model", "cv_runtime_seconds_mae", "against {:.1f}~s", ms)
stated("criterion 6 after the refit", "crit6_4252_mono", "{:.3f}", ms)
stated("rank sum, monotone, all runs", "ranksum_all_hgbr_mono", "({:.0f} for the monotone model", ms)
stated("rank sum, gradient boosting, all runs", "ranksum_all_hgbr", "{:.0f} for the published gradient boosting", ms)
stated("rank sum, random forest, all runs", "ranksum_all_rf", "{:.0f} for the random forest", ms)
stated("failed BoFire campaigns", "mf_failed_n", "In {:.0f} of its 20 campaigns", ms)
stated("BoFire proposals at 1/9", "bmf_share_19_proposals", "{:.0f}\\% of its proposals", ms)
stated("hyperparameter sets", "v2_sets", "{:,.0f}", ms, let)

stated("RTX 2080 Ti GPU-days of version 1", "v1_gpu_days", "{:.0f} RTX 2080 Ti GPU-days", ms)
stated("A100 GPU-days of version 2", "v2_gpu_days", "{:.1f} A100 GPU-days", ms)
stated("A100 runs", "v2_a100", "{:,.0f} A100 runs", ms)
stated("median set ratio of MAE, v2 to v1", "cv_set_ratio_mae", "{:.3f}", ms, let)
stated("median set ratio of RMSE, v2 to v1", "cv_set_ratio_rmse", "{:.3f}", ms)
stated("runs with higher MAE in v2", "cv_run_up_mae", "{:.1f}\\%", ms, let)
stated("Spearman of set means, v1 to v2", "cv_set_rho_mae", "is {:.2f} for MAE", ms)
stated("Spearman of set means, v1 to v2 (letter)", "cv_set_rho_mae", "$\\rho = {:.2f}$ between the two versions", let)
stated("within-set SD of MAE, 5th percentile", "sd_mae_p5", "{:.4f}", ms)
stated("within-set SD of MAE, 95th percentile", "sd_mae_p95", "to {:.3f}~eV", ms)
stated("within-set SD of runtime, 95th percentile", "sd_runtime_p95", "to {:.0f}~s", ms)
stated("fold range of MAE SD", "sd_mae_fold", "{:.0f}-fold", ms, let)
stated("fold range of runtime SD", "sd_runtime_fold", "{:.0f}-fold", ms)
stated("SD against mean, MAE", "sd_mae_rho", "$\\rho = {:.2f}$", ms)
stated("SD against mean, runtime", "sd_runtime_rho", "$\\rho = {:.2f}$", ms)
stated("skewness, MAE", "sd_mae_skew", "skewness {:.2f}", ms)
stated("held-out sets of the noise ablation", "abl_test_sets", "{:,.0f} held-out sets", ms)
stated("held-out runs of the noise ablation", "abl_test_runs", "{:,.0f} runs", ms)
stated("single run at 1/9, random sets", "pf_mae_random_19_single", "$\\rho = {:.2f}$", ms)
stated("set means at 1/9, good sets", "pf_mae_good_19_rho", "$\\rho = {:.2f}$", ms)
stated("cost ratio at 1/9, random sets", "pf_cost_random_19", "median {:.2f} of one at full fidelity", ms)
stated("CPU minus A100 MAE", "cpu_mae_mean", "{:.4f}~eV higher", ms)
stated("standard error of the CPU difference", "cpu_mae_se", "standard error {:.4f}~eV", ms)
stated("SD of the CPU difference", "cpu_mae_sd", "({:.3f}~eV)", ms)
stated("SD between repeats", "cpu_mae_rep_sd", "({:.3f}~eV)", ms)
stated("runs done on both devices", "cpu_mae_n", "{:,.0f} runs done on both", ms)
stated("held-out error of MAE", "cv_mae_mae", "{:.3f}~eV for MAE", ms)
stated("held-out error of RMSE", "cv_rmse_mae", "{:.3f}~eV for RMSE", ms)
stated("rank sum at selection, monotone", "ranksum_sel_hgbr_mono", "rank sum of {:.0f}", ms)
stated("rank sum at selection, gradient boosting", "ranksum_sel_hgbr", "against {:.0f} for the published", ms)
stated("noise ratio, random sets at 1", "noise_ratio_random_1", "{:.1f} times the measured", ms)
stated("noise ratio, good sets at 1", "noise_ratio_good_1", "{:.1f} times for good sets", ms)
stated("noise ratio, random sets at 1/9", "noise_ratio_random_19", "{:.1f} and", ms)
stated("median runtime at full fidelity", "mf_median_rt", "({:.0f}~s for random", ms)
stated("budget of the multi-fidelity test", "mf_B_h", "{:.1f} GPU hours", ms)
stated("CrabNet reference value", "ref_crabnet", "{:.3f}~eV", ms)

# %% report
w = max(len(r[1]) for r in rows)
bad = [r for r in rows if not r[4]]
for src, label, ours, siv, good in rows:
    print(f"{'ok ' if good else 'BAD'} {src:<10} {label:<{w}}  {ours:<28} SI: {siv}")
print(f"{len(rows) - len(bad)} of {len(rows)} checks agree")
sys.exit(1 if bad else 0)
