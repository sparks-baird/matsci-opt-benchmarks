"""Independent check of the Supplementary Information numbers and of the paper and letter.

Part 1 recomputes key numbers from the data by routes that differ from ``make_si.py``
(sets linked to version 1 rows through the ``v1_row`` column instead of hashed
hyperparameters, the unseen points from a binomial model instead of the observed share,
nearest neighbours with a k-d tree, correlations with SciPy) and compares them with
``si/values.json``. Part 2 checks that the numbers the manuscript and the response letter
state agree with ``si/values.json`` at the precision they are given. The account of
version 1 (run record, cross-validation error, order of the surrogate selection) is in
the appendix of the letter, so those numbers are checked there.

Run from the repository root after ``make_si.py``::

    python reports/crabnet_hyperparameter_immi/revision/check_si_numbers.py
"""
import binascii
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

import joblib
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
SUP = (HERE / "supplementary.tex").read_text()
SIT = re.sub(r"\\sival\{([^}]*)\}", lambda m_: SIV[m_.group(1)], SUP)
TV = json.loads((HERE / "revision/optimizer_comparison/results/text_values.json").read_text())["values"]
rows = []


def si(key):
    """Numeric value of an SI value string such as '41,548', '83.4\\%' or '$-$0.018'."""
    return float(SIV[key].replace("$-$", "-").replace("\\%", "").replace(",", ""))


def agree(label, ours, key, tol):
    rows.append(("data", label, f"{ours:.6g}", SIV[key], abs(ours - si(key)) <= tol))


def in_si(label, key):
    """A number that moved from the manuscript to the SI: the SI must state it."""
    rows.append(("SI", label, SIV[key], SIV[key], f"\\sival{{{key}}}" in SUP))


def literal(label, text, source, *docs):
    """A number written out in a document, taken from a results file (source)."""
    for name, doc in docs:
        rows.append((name, label, text, source, text in doc))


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

# trade-offs under the sum constraint, from the per-problem results, and the surrogate against real runs
to = pd.read_csv(HERE / "figures/constraint_tradeoff.csv")
cost = to["sum_best"] - to["box_best"]
for n_ in (5, 10, 20):
    k_ = to["n"] == n_
    agree(f"cost of the sum constraint, n = {n_}", np.median(cost[k_]), f"to_{n_}_cost", 0.0005)
    agree(f"problems above the noise, n = {n_}", int((cost[k_] > 0.011).sum()), f"to_{n_}_cost_above", 0)
    agree(f"sum needed, n = {n_}", np.median(to.loc[k_, "budget_needed"]), f"to_{n_}_sum_needed", 0.05)
    for m_ in ("box", "sum"):
        h_ = to.loc[k_, f"{m_}_half_runtime"]
        agree(f"halving the runtime, {m_}, n = {n_}", np.median(h_[h_ <= 0.5]), f"to_{n_}_half_{m_}", 0.0005)
        agree(f"MAE against runtime, {m_}, n = {n_}", np.median(to.loc[k_, f"{m_}_rho_rt"]), f"to_{n_}_rho_{m_}", 0.005)
mono_mae = joblib.load(Path("~/.cache/crabnet_si/v3/surrogate_models_hgbr_mono.pkl").expanduser())["mae"]
real = pd.read_csv(ROOT / "data/processed/crabnet_v2_dummy/results_v2.csv")
real = real[real["gpu"].str.contains("A100")]
X_ = pd.get_dummies(real, columns=["elem_prop"], dtype=int).assign(use_RobustL1=(real["criterion"] == "RobustL1").astype(int), mae_rank=0.5)
X_["bias"] = X_["bias"].astype(int)
real = real.assign(pred=mono_mae.predict(X_[list(mono_mae.feature_names_in_)]))
for b_ in ("simplex", "sobol"):
    e_ = real[real["block"] == b_].groupby("set_id")[["mae", "pred"]].mean()
    agree(f"surrogate against real runs, {b_}, error", np.abs(e_["pred"] - e_["mae"]).mean(), f"real_{b_}_error", 0.0005)
    agree(f"surrogate against real runs, {b_}, mean difference", (e_["pred"] - e_["mae"]).mean(), f"real_{b_}_bias", 0.0005)
    agree(f"surrogate against real runs, {b_}, Spearman", np.corrcoef(e_["mae"].rank(), e_["pred"].rank())[0, 1], f"real_{b_}_rho", 0.005)
rep_ = v2.groupby("set_id").size()
first_ = v2.drop_duplicates("set_id").set_index("set_id")
agree("largest |rho| of repeats with a numerical input", max(abs(np.corrcoef(first_[n].rank(), rep_.rank())[0, 1]) for n in names), "rep_rho_max", 0.0005)

# %% Part 2: the numbers the manuscript (ms) and the letter state
ms, let, sup = ("manuscript", MS), ("letter", LET), ("SI", SIT)
stated("runs of version 1", "v1_all_runs", "{:,.0f}", let)
stated("scheduled points", "v1_D", "{:,.0f}", let)
stated("completed share of scheduled runs", "v1_done", "{:.1f}\\%", let)
stated("scheduled points without a run", "v1_unseen", "an estimated {:.0f}", let)
# the correction of the submitted value of about 2.6 repeats per set is in the letter, not the paper
stated("generated points never scheduled (letter)", "v1_dropped", "counts the {:,.0f} generated points", let)
stated("runs of version 1 per generated point (letter)", "v1_all_runs", "({:,.0f} / 65,536)", let)
stated("mean repeats per set", "rep_mean", "({:.2f}; at most 5;", ms)
stated("mean repeats per set, one decimal", "rep_mean", "on average {:.1f} repeats", ms, let)
stated("mean repeats per set, abstract", "rep_mean", "an average of {:.1f} repeats each", ms)
stated("mean repeats per set (SI)", "rep_mean", "{:.2f} on average", sup)
stated("repeats against hyperparameters", "rep_rho_max", "at most {:.3f}", ms)
in_si("repeats against hyperparameters", "rep_rho_max")
stated("mean repeats per set (letter)", "rep_mean", "repeats per set is {:.2f}", let)
stated("Ax draw limit", "max_draws", "{:,.0f} draws", sup, let)
stated("median KS, sets against Sobol", "mg_dr_median", "{:.3f}", sup, let)
stated("median KS, regenerated chain against Sobol", "mg_cr_median", "{:.3f}", let)
stated("largest |rho| between inputs", "inp_sets_max", "up to {:.2f}", ms, let)
stated("largest |rho| between inputs, Sobol", "inp_sobol_max", "against {:.2f}", ms, let)
stated("MP effective inputs, lowest", "ct_mp_neff_lo", "{:.0f} to", ms)
stated("MP effective inputs, highest", "ct_mp_neff_hi", "to {:.0f} effective", ms)
stated("effective inputs of MAE under the constraint", "ct_sum_mae_neff", "{:.1f} effective inputs", ms)
in_si("alpha share of MAE importance", "ct_sum_mae_top")
in_si("lowest runtime predicted on seconds", "sec_min_19")
stated("held-out runtime error, log model", "cv_runtime_mae", "{:.1f}~s", ms)
in_si("held-out runtime error, seconds model", "cv_runtime_seconds_mae")
stated("criterion 6 after the refit (letter)", "crit6_4252_mono", "{:.3f}", let)
for k_ in ["ranksum_all_hgbr_mono", "ranksum_all_hgbr", "ranksum_all_rf"]:
    in_si(f"rank sum, all runs ({k_[12:]})", k_)
stated("failed BoFire campaigns", "mf_failed_n", "in {:.0f} of its 20 campaigns", ms)
stated("BoFire proposals at 1/9", "bmf_share_19_proposals", "{:.0f}\\% of its proposals", ms)
stated("hyperparameter sets", "v2_sets", "{:,.0f}", ms, let)
# the sum constraint: Section 2.2 and the letter against the SI values
stated("sum needed, n = 10 and 20", "to_10_sum_needed", "a sum of about {:.1f} or " + SIV["to_20_sum_needed"], ms)
stated("cost of the constraint, n = 10 and 20", "to_10_cost", "a median of {:.3f} or " + SIV["to_20_cost"] + "~eV", ms)
stated("cost of the constraint, n = 5", "to_5_cost", "higher by {:.3f}~eV and above the noise in " + SIV["to_5_cost_above"] + " of " + SIV["to_5_problems"] + " problems", ms)
literal("benchmark problems of the constraint test", f"{len(to)} benchmark problems", "constraint_tradeoff.csv", ms, let)
literal("surrogate under the constraint, mean difference", f"reads {-si('real_simplex_bias'):.3f}~eV too low", SIV["real_simplex_bias"], ms)
stated("surrogate under the constraint, Spearman", "real_simplex_rho", "rank correlation {:.2f}", ms)
stated("surrogate without the constraint, Spearman", "real_sobol_rho", "against {:.2f} without the constraint", ms)
for k_ in ["to_10_cost", "to_20_cost", "to_5_sum_needed", "to_10_rho_sum", "to_20_half_sum", "real_simplex_error", "real_simplex_bias", "real_sobol_error"]:
    in_si(f"sum constraint ({k_})", k_)

stated("RTX 2080 Ti GPU-days of version 1", "v1_gpu_days", "{:.0f} RTX 2080 Ti GPU-days", let)
stated("A100 GPU-days", "v2_gpu_days", "{:.1f} A100 GPU-days", ms)
literal("A100 GPU-days, abstract", f"({a100['runtime'].sum() / 86400:.0f} NVIDIA A100 GPU-days)", "data", ms)
literal("median and longest A100 run", f"a median of {a100['runtime'].median():.0f}~s and at most {a100['runtime'].max():,.0f}~s", "data", ms)
stated("A100 runs", "v2_a100", "{:,.0f} A100 runs", ms)
stated("median set ratio of MAE, v2 to v1", "cv_set_ratio_mae", "{:.3f}", let)
stated("median set ratio of RMSE, v2 to v1", "cv_set_ratio_rmse", "{:.3f}", let)
stated("runs with higher MAE in v2", "cv_run_up_mae", "{:.1f}\\%", let)
stated("Spearman of set means, v1 to v2", "cv_set_rho_mae", "is {:.2f} for MAE", let)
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
stated("single run at 1/9, random sets", "pf_mae_random_19_single", "as well ({:.2f} and", ms)
stated("set means at 1/9, good sets", "pf_mae_good_19_rho", "$\\rho = {:.2f}$", ms)
stated("cost ratio at 1/9, random sets", "pf_cost_random_19", "costs a median {:.2f} and", ms)
for k_ in ["cpu_mae_mean", "cpu_mae_se", "cpu_mae_sd", "cpu_mae_rep_sd", "cpu_mae_n"]:
    in_si(f"CPU against A100 ({k_})", k_)
stated("held-out error of MAE", "cv_mae_mae", "{:.3f}~eV for MAE", ms)
stated("held-out error of RMSE", "cv_rmse_mae", "{:.3f}~eV for RMSE", ms)
stated("rank sum, monotone", "ranksum_all_hgbr_mono", "rank sum of {:.0f} against", ms)
stated("rank sum, gradient boosting", "ranksum_all_hgbr", "against {:.0f} for the gradient boosting model", ms)
stated("rank sum, random forest", "ranksum_all_rf", "and {:.0f} for the random forest", ms)
stated("rank sum at selection, monotone (letter)", "ranksum_sel_hgbr_mono", "rank sum of {:.0f}", let)
stated("rank sum at selection, gradient boosting (letter)", "ranksum_sel_hgbr", "against {:.0f} for the version 2 gradient boosting", let)
# Table 1 of the manuscript is the criteria table of the SI
crit_ = [l_ for l_ in (HERE / "si/tab_criteria.tex").read_text().splitlines() if l_[:2] in ("1.", "2.", "3.", "4.", "5.", "6.", "7.") or l_.startswith("Rank sum")]
for l_ in crit_:
    vals_ = " & ".join(c_.strip() for c_ in l_.rstrip("\\ ").split("&")[1:])
    literal(f"Table 1, {l_.split('&')[0].strip()[:28]}", vals_ + " \\\\", "si/tab_criteria.tex", ms)
stated("noise ratio, random sets at 1", "noise_ratio_random_1", "{:.1f} times the measured", ms)
stated("noise ratio, good sets at 1", "noise_ratio_good_1", "{:.1f} times for good sets", ms)
in_si("noise ratio, random sets at 1/9", "noise_ratio_random_19")
in_si("median runtime at full fidelity", "mf_median_rt")
stated("budget of the multi-fidelity test", "mf_B_h", "{:.1f} GPU hours", ms)
stated("CrabNet reference value", "ref_crabnet", "{:.3f}~eV", ms)

# held-out error with near neighbors kept out (Section 4, Usage Notes, letter; the details are in the SI)
in_si("nearest training set, split by set", "hc_nn_set_median")
in_si("nearest training set, split by cluster", "hc_nn_cluster_median")
in_si("paired random sets to nearest deposited set", "hc_nn_paired_random_median")
stated("cluster split, MAE, monotone", "hc_cluster_hgbr_mono_mae", "the errors are {:.3f}~eV,", ms)
stated("cluster split, runtime, monotone", "hc_cluster_hgbr_mono_runtime", "and {:.1f}~s ($R^2$ = 0.92", ms)
stated("paired random sets, MAE, monotone", "hc_paired_hgbr_mono_mae", "design ({:.3f}~eV,", ms)
stated("paired random sets, runtime, monotone", "hc_paired_hgbr_mono_runtime", "and {:.1f}~s). About", ms)
stated("Usage Notes, MAE at new sets", "hc_cluster_hgbr_mono_mae", "about {:.3f}~eV, twice the error", ms)
for k_ in ["hc_cluster_rf_mae", "hc_cluster_rf_best10", "hc_cluster_hgbr_mae", "hc_cluster_hgbr_best10", "hc_cluster_hgbr_mono_mae", "hc_cluster_hgbr_mono_best10"]:
    in_si(f"criteria 1 and 2 by cluster ({k_[11:]})", k_)
stated("letter, cluster split, monotone", "hc_cluster_hgbr_mono_mae", "({:.3f} against", let)
stated("letter, split by set, monotone", "cv_mae_mae", "against {:.3f}~eV for MAE for the surrogate", let)
stated("letter, cluster split, GB", "hc_cluster_hgbr_mae", "gives {:.3f} and", let)
stated("letter, cluster split, RF", "hc_cluster_rf_mae", "and {:.3f}~eV for the other two candidates", let)
# noise models with the split by cluster (Section 4, letter)
stated("noise, cluster split, held-out sets", "ablc_test_sets", "({:,.0f} held-out sets", let)
stated("noise, cluster split, runtime CRPS, M1", "ablc_runtime_m1_crps", "({:.2f} against", let)
stated("noise, cluster split, runtime CRPS, M2", "ablc_runtime_m2_crps", "against {:.2f}~s", let)
tab_noise = ("SI table", (HERE / "si/tab_noisemodels.tex").read_text())
stated("noise, cluster split, runtime CRPS, M1 (SI table)", "ablc_runtime_m1_crps", "& {:.2f} &", tab_noise)
stated("noise, cluster split, runtime CRPS, M2 (SI table)", "ablc_runtime_m2_crps", "& {:.2f} &", tab_noise)
for k_ in ["ablc_test_sets", "ablc_test_runs", "ablc_mae_m1_cov80", "ablc_runtime_m1_cov80"]:
    in_si(f"noise, cluster split ({k_})", k_)
# tuned against default gradient boosting settings (Section 4, Usage Notes, S-7.3, letter)
stated("default settings, cluster split, MAE", "hd_cluster_hgbr_def_mae", "({:.3f}~eV with whole clusters held out;", ms)
stated("default settings, cluster split, MAE (letter)", "hd_cluster_hgbr_def_mae", "({:.3f}~eV with whole clusters held out)", let)
in_si("default settings against the chosen surrogate", "hd_gain_pct")
stated("default settings, split by set, MAE (SI table)", "hd_set_hgbr_def_mae", "Default & {:.4f} &", ("SI table", (HERE / "si/tab_heldoutsettings.tex").read_text()))
for k_ in ["hd_cluster_hgbr_def_mae", "hd_cluster_hgbr_mono_mae", "hd_paired_hgbr_def_mae", "hd_rule_set_hgbr_mono", "hd_rule_set_hgbr_def", "hd_rule_cluster_hgbr_def"]:
    in_si(f"default settings ({k_})", k_)
# numbers written out in the SI (moved from Section 4), against the campaign results
sup_tv = [("RMS_BEST10", "its root-mean-square is {}~eV among the best tenth"), ("RMS_ALL", "against {}~eV overall"),
          ("PAIRED_SD_GOOD", "{}~eV for the good paired sets"), ("PAIRED_SD_RAND", "{}~eV for the random ones"),
          ("DEP_SD_BEST", "it is {}~eV for the best tenth of sets"), ("DEP_SD_ALL", "{}~eV for all of them"),
          ("RHO_RANK_GAUSS", "$\\rho = {}$ between the two rankings"), ("BO_GAUSS_DROP", "lost {} of gain on average with constant noise"),
          ("BO_RANK_DROP_PHRASE", "and {} with the measured noise"), ("PICK_GAUSS", "lost {} against"), ("PICK_RANK", "against {}. Paired")]
for k_, f_ in sup_tv:
    literal(f"SI, noise near the optimum ({k_})", f_.format(TV[k_]), TV[k_], sup)
m_ = re.search(r"costs a median (\d+)% or (\d+)% of the same set at 1 .*?for the random paired sets, (\d+)% and (\d+)%", TV["NEW_TESTS_MD"])
literal("SI, surrogate cost ratios at 1/9 and 1/3", f"median {m_.group(1)}\\% or {m_.group(2)}\\% of the same set", f"{m_.group(1)}%, {m_.group(2)}%", sup)
literal("SI, measured cost ratios at 1/9 and 1/3", f"against {m_.group(3)}\\% and {m_.group(4)}\\% measured", f"{m_.group(3)}%, {m_.group(4)}%", sup)
m_ = re.search(r"\(([0-9.]+) against ([0-9.]+)~eV; difference ([0-9.]+)~eV, 95\\% interval (\$-\$[0-9.]+|[0-9.]+) to ([0-9.]+)\)", TV["NEW_TESTS_PARAGRAPH"])
literal("SI, BoFire multi-fidelity, campaigns that spent the budget", m_.group(0), "text_values NEW_TESTS_PARAGRAPH", sup)
imp_ = pd.read_csv(HERE / "revision/optimizer_comparison/results/importance.csv").sort_values("first_order", ascending=False)
fo_ = imp_["first_order"].to_numpy()
literal("SI, first-order shares of alpha and emb_scaler", f"first-order shares of {fo_[0]:.2f} and {fo_[1]:.2f} (together {100 * fo_[:2].sum():.0f}\\%)", "importance.csv", sup)
literal("SI, first-order share of the four largest", f"the four explain {100 * fo_[:4].sum():.0f}\\%", "importance.csv", sup)
literal("manuscript, first-order share of alpha and emb_scaler", f"alone explain {100 * fo_[:2].sum():.0f}\\% of its variance", "importance.csv", ms)

# %% Part 3: numbers added in the final round, recomputed from the data and the campaign results
g = v2.groupby("set_id").agg(mae=("mae", "mean"), rmse=("rmse", "mean"), tf=("train_frac", "first"))
g["rt"] = a100.groupby("set_id")["runtime"].mean()
g = g[g["tf"] >= 0.9].dropna()


def front(x, y):
    """Number of non-dominated points when both x and y are minimized."""
    y = y[np.lexsort((y, x))]
    return int((y < np.concatenate([[np.inf], np.minimum.accumulate(y)[:-1]])).sum())


both = ("manuscript", MS), ("letter", LET), ("SI", SUP)
literal("sets with train_frac of at least 0.9", f"{len(g):,} sets with \\texttt{{train\\_frac}} $\\ge 0.9$", "data", *both)
rho_ = [stats.spearmanr(g[c], g["rt"]).statistic for c in ("mae", "rmse")]
assert round(rho_[0], 2) == round(rho_[1], 2)
literal("accuracy against runtime, train_frac of at least 0.9", f"both correlations are $-{-rho_[0]:.2f}$", "data", *both[:2])
literal("accuracy against runtime, train_frac of at least 0.9", f"is $-{-rho_[0]:.2f}$ for both MAE and RMSE", "data", both[2])
literal("fronts, train_frac of at least 0.9", f"the fronts have {front(g['mae'].to_numpy(), g['rt'].to_numpy())} and {front(g['rmse'].to_numpy(), g['rt'].to_numpy())} sets", "data", *both)
n_rep = a100.groupby("set_id").size()
n_rep = n_rep[n_rep >= 3]
rng = np.random.default_rng(0)
sim = np.concatenate([np.sqrt(stats.chi2.rvs(k - 1, size=c, random_state=rng) / (k - 1)) for k, c in n_rep.value_counts().items()])
fold = np.quantile(sim, 0.95) / np.quantile(sim, 0.05)
literal("fold range of the SD with constant noise", f"about {fold:.0f}-fold", f"{fold:.2f} (simulation)", *both)
literal("fold range of the SD with constant noise (SI)", f"({fold:.1f}-fold in a simulation", f"{fold:.2f} (simulation)", ("SI", SUP))
literal("noise ranks in the data", f"run from {v2['mae_rank'].min():.1f} to {v2['mae_rank'].max():.0f} with a median of {v2['mae_rank'].median():.1f}", "data", ("manuscript", MS), ("letter", LET))
paired_all = pd.read_csv(HERE / "revision/paired_fidelity/paired_runs_all.csv.gz")
lowest = min(v2["mae"].min(), paired_all.loc[paired_all["source"] == "a100", "mae"].min())
literal("lowest measured MAE of a run", f"lowest run {lowest:.3f}~eV", "data", ("manuscript", MS), ("SI", SUP))
RES = HERE / "revision/optimizer_comparison/results"
ref_ = pd.read_csv(RES / "references.csv").set_index("benchmark").loc["crabnet"]
literal("best value any campaign found", f"({ref_['study_best']:.3f}~eV)", "references.csv", ("manuscript", MS), ("letter", LET), ("SI", SUP))
rk = pd.read_csv(RES / "rankings.csv")
gain = rk[(rk["benchmark"] == "crabnet") & (rk["noise"] == "rank")].set_index("method").loc[["ax", "ax_saasbo", "bofire"], "gain_mean"]
gain2 = gain * (ref_["random_median"] - ref_["reference"]) / (ref_["random_median"] - ref_["study_best"])
literal("mean gain with the study best as the reference", f"the mean gain is {gain2.mean():.2f}", "rankings.csv, references.csv", ("manuscript", MS), ("letter", LET))
literal("gains with the study best as the reference (SI)", ", ".join(f"{v_:.2f}" for v_ in gain2[:2]) + f" and {gain2.iloc[2]:.2f}", "rankings.csv, references.csv", ("SI", SUP))
# share of the GPU time that Hyperband spent on rungs a standard Hyperband would skip (Optuna's bracket of a trial is
# crc32("<study>_<trial>") mod 17, with 9, 5 and 3 of the 17 for the brackets that start at 1/9, 1/3 and 1)
ev = pd.read_csv(RES / "crabnet_mf_mo_evaluations.csv.gz")
ev = ev[(ev["test"] == "crabnet_mf") & ev["method"].isin(["hyperband", "tpe_hyperband"])]
m_ = np.array([binascii.crc32(f"crabnet_mf/rank/{a_}/{b_}_{int(c_)}".encode()) % 17 for a_, b_, c_ in zip(ev["method"], ev["seed"], ev["trial"])])
extra = ((m_ >= 9) & (m_ < 14) & (ev["rung"] == 1)) | ((m_ >= 14) & (ev["rung"] < 9))
share = (ev["cost_s"] * extra).groupby(ev["method"]).sum() / ev["cost_s"].groupby(ev["method"]).sum()
literal("GPU time of Hyperband on rungs a standard Hyperband would skip", f"({100 * share['hyperband']:.1f}\\% and {100 * share['tpe_hyperband']:.1f}\\% of the GPU time", "crabnet_mf_mo_evaluations.csv.gz", ("SI", SUP))

# %% report
w = max(len(r[1]) for r in rows)
bad = [r for r in rows if not r[4]]
for src, label, ours, siv, good in rows:
    print(f"{'ok ' if good else 'BAD'} {src:<10} {label:<{w}}  {ours:<28} SI: {siv}")
print(f"{len(rows) - len(bad)} of {len(rows)} checks agree")
sys.exit(1 if bad else 0)
