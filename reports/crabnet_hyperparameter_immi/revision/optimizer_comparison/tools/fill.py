"""Fill templates/*.tex with the numbers from the collect outputs, and with a third
argument put the filled text into the manuscript and the response letter:

    python tools/fill.py results . ../..
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

d, out = Path(sys.argv[1]), Path(sys.argv[2])
rk = pd.read_csv(d / "rankings.csv")
sep = pd.read_csv(d / "separation.csv")
camp = pd.read_csv(d / "campaigns.csv")
s = json.loads((d / "summary.json").read_text())
OWN = {"crabnet": "rank", "particle_packing": "rank", "fullerenes": "bnn", "suzuki_i": "bnn", "hplc": "bnn", "oer_plate_3496": "bnn", "branin": "gauss", "levy": "gauss", "styblinski_tang": "gauss"}
OLY = ["fullerenes", "suzuki_i", "hplc", "oer_plate_3496", "branin", "levy", "styblinski_tang"]
LOW = ["fullerenes", "suzuki_i", "oer_plate_3496", "branin"]
BO = ["ax", "ax_saasbo", "bofire"]
NAME = {"ax": "Ax", "ax_saasbo": "Ax with SAASBO", "bofire": "BoFire", "ga": "the genetic algorithm", "random": "random search", "sobol": "Sobol", "lhs": "Latin hypercube", "grid": "grid search"}
f2 = lambda x: f"{x:.2f}".replace("-", "$-$") if x < 0 else f"{x:.2f}"
W = s["kendall_w"]["noisy"]
e = sep[[OWN[b] == n for b, n in zip(sep.benchmark, sep.noise)]].set_index("benchmark")["epsilon_squared"]
bo = rk[rk.method.isin(BO)].groupby(["benchmark", "noise"])["gain_mean"].mean()
v = {
    "RHO_CONSENSUS": f2(W["spearman_crabnet_vs_consensus_of_others"]),
    "W_ALL": f2(W["kendall_w"]),
    "W_NO_CRABNET": f2(W["kendall_w_without_crabnet"]),
    "EPS_CRABNET": f2(e["crabnet"]),
    "EPS_OLY_LO": f2(e[OLY].min()),
    "EPS_OLY_HI": f2(e[OLY].max()),
    "BO_CRABNET": f2(bo["crabnet", "rank"]),
    "BO_HPLC": f2(bo["hplc", "bnn"]),
    "BO_ST": f2(bo["styblinski_tang", "gauss"]),
    "BO_LOW_LO": f2(min(bo[b, OWN[b]] for b in LOW)),
    "BO_LOW_HI": f2(max(bo[b, OWN[b]] for b in LOW)),
    "RHO_RANK_GAUSS": f2(s["ranking_correlation_noise_vs_baseline"]["crabnet/rank_vs_gauss"]["spearman"]),
    "PP_NONE": f2(bo["particle_packing", "none"]),
    "PP_RANK": f2(bo["particle_packing", "rank"]),
}
# CrabNet's ranking against each other benchmark's, and the other benchmarks against each
# other (Spearman correlation of the strategies' mean gains, own noise; agreement.csv)
ag = pd.read_csv(d / "agreement.csv")
ag = ag[ag.condition == "noisy"]
has_crab = (ag.benchmark_a == "crabnet") | (ag.benchmark_b == "crabnet")
pair_crab, pair_others = ag.loc[has_crab, "spearman"].mean(), ag.loc[~has_crab, "spearman"].mean()
v["RHO_PAIR_CRAB"], v["RHO_PAIR_OTHERS"] = f2(pair_crab), f2(pair_others)
# CrabNet reference value, rank-noise size and spread over the Sobol points (references.csv)
refs = pd.read_csv(d / "references.csv").set_index("benchmark").loc["crabnet"]
what = {"dataset_emulated_best": "the lowest noise-free MAE that the surrogate predicts at \\texttt{train\\_frac} = 1 for any deposited hyperparameter set", "study_best": "the best point found by any campaign", "sobol_16384_best": "the best of 16,384 Sobol points"}
v["CRAB_REF"] = f"{refs['reference']:.3f}"
v["CRAB_REF_WHAT"] = next(w for k, w in what.items() if np.isclose(refs[k], refs["reference"]))
v["CRAB_NOISE_RMS"] = f"{refs['noise_rms_rank']:.3f}"
v["CRAB_SD"] = f"{refs['sobol_sd']:.3f}"
# CrabNet noise near the optimum: rank-noise size among the best tenth of the points that
# random search and the space-filling designs evaluated, and what each noise costs the
# point a user would pick (best observation) for the non-adaptive designs, whose
# evaluated points are the same with and without noise
ev = pd.read_csv(d / "evaluations.csv.gz", usecols=["benchmark", "noise", "method", "observed", "noise_free"])
ev = ev[(ev.benchmark == "crabnet") & (ev.noise == "rank") & ev.method.isin(["random", "sobol", "lhs"])]
dev = ev.observed - ev.noise_free
best = ev.noise_free <= ev.noise_free.quantile(0.1)
rms_best, rms_all = (dev[best] ** 2).mean() ** 0.5, (dev ** 2).mean() ** 0.5
v["RMS_BEST10"] = f"{rms_best:.3f}"
v["RMS_ALL"] = f"{rms_all:.3f}"
# measured run-to-run spread of MAE near the optimum and overall: median standard deviation
# between repeats in the paired runs at full fidelity (revision/paired_fidelity/measured.json)
# and in the deposited version 2 sets with at least three runs and train_frac >= 0.8, best
# tenth of those sets by mean MAE against all of them (noise falls with train_frac, so the
# comparison holds it nearly fixed)
pmj_sd = json.loads((Path(__file__).resolve().parents[2] / "paired_fidelity" / "measured.json").read_text())
sd_good, sd_rand = (pmj_sd["groups"][g]["median_within_set_sd_eV"]["1"] for g in ("good", "random"))
v["PAIRED_SD_GOOD"], v["PAIRED_SD_RAND"] = f"{sd_good:.4f}", f"{sd_rand:.4f}"
dep = pd.read_parquet(Path(__file__).resolve().parents[5] / "data" / "processed" / "crabnet_hyperparameter" / "crabnet_hyperparameter_v2.parquet", columns=["set_id", "train_frac", "mae"])
dep = dep.groupby("set_id").agg(n=("mae", "size"), mean=("mae", "mean"), sd=("mae", "std"), tf=("train_frac", "first"))
dep = dep[(dep.n >= 3) & (dep.tf >= 0.8)]
sd_dep_best, sd_dep_all = dep.sd[dep["mean"] <= dep["mean"].quantile(0.1)].median(), dep.sd.median()
v["DEP_SD_BEST"], v["DEP_SD_ALL"] = f"{sd_dep_best:.4f}", f"{sd_dep_all:.4f}"
ne = pd.read_csv(d / "noise_effect.csv")
ne = ne[(ne.benchmark == "crabnet") & (ne.baseline == "none") & ne.method.isin(["random", "grid", "sobol", "lhs"])]
for key, nz in (("PICK_RANK", "rank"), ("PICK_GAUSS", "gauss")):
    v[key] = f2(-ne.loc[ne.noise == nz, "difference_incumbent"].mean())
# what each noise costs the best point found by the model-based strategies (paired by seed)
ne_bo = pd.read_csv(d / "noise_effect.csv")
ne_bo = ne_bo[(ne_bo.benchmark == "crabnet") & (ne_bo.baseline == "none") & ne_bo.method.isin(BO)]
drop = {nz: -ne_bo.loc[ne_bo.noise == nz, "difference"].mean() for nz in ("rank", "gauss")}
v["BO_RANK_DROP"], v["BO_GAUSS_DROP"] = f2(drop["rank"]), f2(drop["gauss"])
v["BO_RANK_DROP_PHRASE"] = "none" if drop["rank"] < 0.005 else v["BO_RANK_DROP"]
# the loss of gain that the measured noise causes Ax and Ax with SAASBO (paired by seed)
eff = ne_bo[ne_bo.noise == "rank"].set_index("method")
for key, m in (("AX", "ax"), ("SAAS", "ax_saasbo")):
    v[f"{key}_NOISE_DROP"] = f2(-eff.loc[m, "difference"])
    v[f"{key}_NOISE_CI"] = f"{f2(-eff.loc[m, 'ci_hi'])} to {f2(-eff.loc[m, 'ci_lo'])}"
c = camp[(camp.benchmark == "crabnet") & (camp.noise == "rank")].groupby("method").agg(n=("final_best", "size"), mae=("final_best", "mean"), g=("gain", "mean"))
parts = []
for i, m in enumerate(sorted([m for m in BO if m in c.index], key=lambda m: c.loc[m, "mae"])):
    r = c.loc[m]
    note = f"; {int(r.n)} of 20 campaigns finished" if r.n < 20 else ""
    lead = " reached a mean best MAE of " if i == 0 else " "
    parts.append(f"{NAME[m]}{lead}{r.mae:.3f}~eV ($g = {f2(r.g)}${note})")
missing = [NAME[m] for m in BO if m not in c.index]
des = c.loc[[m for m in ["sobol", "lhs", "ga"] if m in c.index], "mae"]
sent = "On CrabNet, after 50 evaluations " + ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]
if missing:
    sent += " (" + " and ".join(missing) + ": campaigns still running)"
sent += f", against {c.loc['random', 'mae']:.3f}~eV for random search, {des.min():.3f} to {des.max():.3f}~eV for the Sobol and Latin hypercube designs and the genetic algorithm, and {c.loc['grid', 'mae']:.3f}~eV for grid search (Figure~\\ref{{fig:optimizers}})."
v["CRAB_SENTENCE"] = sent
done = len(camp)
v["INTERIM_NOTE"] = "" if done >= 3040 else f" % INTERIM: {done} of 3,040 campaigns; CrabNet numbers change when the remaining campaigns finish"

# interim note for the README summary: which strategy/benchmark cells are incomplete
METHODS = ["random", "grid", "sobol", "lhs", "ga", "ax", "ax_saasbo", "bofire"]
LABEL = {"crabnet": "CrabNet", "particle_packing": "particle packing", "fullerenes": "fullerenes", "suzuki_i": "suzuki_i", "hplc": "HPLC", "oer_plate_3496": "the OER plate", "branin": "Branin", "levy": "Levy", "styblinski_tang": "Styblinski-Tang"}
MNAME = {"ax": "Ax", "ax_saasbo": "Ax + SAASBO", "bofire": "BoFire", "ga": "the GA", "random": "random search", "grid": "grid search", "sobol": "Sobol", "lhs": "LHS"}
expected = {b: 60 if b == "crabnet" else 40 for b in OWN}  # 20 seeds x noise settings
cnt = camp.groupby(["benchmark", "method"]).size()
short = [(b, m, int(cnt.get((b, m), 0))) for b in OWN for m in METHODS if cnt.get((b, m), 0) < expected[b]]
if short:
    cells = "; ".join(f"{LABEL[b]} with {MNAME[m]}, {k} of {expected[b]}" for b, m, k in short)
    benches = sorted({LABEL[b] for b, _, _ in short})
    v["INTERIM_MD"] = (f"**Interim.** Collected while campaigns were still running; finished at the time, over the noise settings: {cells}. "
                       f"Every other strategy is complete on every benchmark. Numbers for {' and '.join(benches)}, and the agreement between benchmarks, change when the rest finish; the others are final.")
else:
    v["INTERIM_MD"] = ""

# the qualitative claims of the texts, checked against the numbers
ne_all = pd.read_csv(d / "noise_effect.csv")
crab_noise = ne_all[(ne_all.benchmark == "crabnet") & (ne_all.noise == "rank") & (ne_all.baseline == "none") & ne_all.method.isin(["ga"] + BO)]
pick = {nz: -ne.loc[ne.noise == nz, "difference_incumbent"].mean() for nz in ("rank", "gauss")}
crab_best = rk[(rk.benchmark == "crabnet") & (rk.noise == "rank")]["gain_mean"].max()
ce = crab_noise.set_index("method")
# constant against measured noise, paired by seed: gain of the adaptive strategies, best
# observation of the non-adaptive designs
rg = ne_all[(ne_all.benchmark == "crabnet") & (ne_all.noise == "rank") & (ne_all.baseline == "gauss")].set_index("method")
fixed = ["random", "grid", "sobol", "lhs"]
same_cost = bool(((rg.loc[["ga"] + BO, "ci_lo"] <= 0) & (rg.loc[["ga"] + BO, "ci_hi"] >= 0)).all()
                 and ((rg.loc[fixed, "ci_lo_incumbent"] <= 0) & (rg.loc[fixed, "ci_hi_incumbent"] >= 0)).all())
checks = {
    "CrabNet separates about as sharply as the least sharp Olympus benchmark (epsilon2 within 0.03 of their lowest, below their median)": bool(abs(e["crabnet"] - e[OLY].min()) <= 0.03 and e["crabnet"] < e[OLY].median()),
    "CrabNet ranking agrees with the consensus of the others (rho >= 0.7)": bool(W["spearman_crabnet_vs_consensus_of_others"] >= 0.7),
    "CrabNet agrees with the other benchmarks at least as well as they agree with each other (mean pairwise Spearman)": bool(pair_crab >= pair_others),
    "BO gain on CrabNet below every 2- to 5-D benchmark": bool(bo["crabnet", "rank"] < min(bo[b, OWN[b]] for b in LOW)),
    "BO gain on CrabNet within 0.15 of HPLC or Styblinski-Tang": bool(min(abs(bo["crabnet", "rank"] - bo["hplc", "bnn"]), abs(bo["crabnet", "rank"] - bo["styblinski_tang", "gauss"])) <= 0.15),
    "best strategy on CrabNet closes only part of the gap (mean gain < 0.8)": bool(crab_best < 0.8),
    "rank and gauss noise give the same CrabNet ranking (rho >= 0.8)": bool(s["ranking_correlation_noise_vs_baseline"]["crabnet/rank_vs_gauss"]["spearman"] >= 0.8),
    "the measured noise lowers the gain of Ax and Ax with SAASBO (intervals below 0); the intervals of the GA and BoFire include 0": bool((ce.loc[["ax", "ax_saasbo"], "ci_hi"] < 0).all() and ((ce.loc[["ga", "bofire"], "ci_lo"] <= 0) & (ce.loc[["ga", "bofire"], "ci_hi"] >= 0)).all()),
    "constant and measured noise cost the model-based strategies about the same (mean losses within 0.02)": bool(abs(drop["gauss"] - drop["rank"]) <= 0.02),
    "constant and measured noise cost about the same (no paired interval between them excludes 0)": same_cost,
    "the noise is about as large near the optimum as overall (RMS among the best tenth over RMS overall 0.8 to 1.25)": bool(0.8 <= rms_best / rms_all <= 1.25),
    "paired runs: run-to-run SD at full fidelity about the same for good and random sets (ratio 0.8 to 1.25)": bool(0.8 <= sd_good / sd_rand <= 1.25),
    "deposited repeats at train_frac >= 0.8: run-to-run SD of the best tenth of sets about the same as of all (ratio 0.8 to 1.25)": bool(0.8 <= sd_dep_best / sd_dep_all <= 1.25),
    "particle-packing noise removes the BO advantage (gain > 0.6 without, < 0.2 with)": bool(bo["particle_packing", "none"] > 0.6 and bo["particle_packing", "rank"] < 0.2),
}
for k, ok in checks.items():
    if not ok:
        print("WARNING, claim no longer holds, rewrite the text:", k, file=sys.stderr)
# SAASBO check: SAASBO assumes that only a few inputs matter. Its gain against default
# Ax, BoFire and random search, paired by seed (95% bootstrap interval over seeds), on
# CrabNet and on the 23-D Styblinski-Tang function, where every input matters equally;
# and how many inputs carry the variance of the surrogate's MAE (importance mode of
# optimizer_benchmark.py, results/importance.csv)
boot_rng = np.random.default_rng(0)
sa_rows = []
for b_, nzs in (("crabnet", ("rank", "none", "gauss")), ("styblinski_tang", ("gauss", "none"))):
    for nz in nzs:
        g = camp[(camp.benchmark == b_) & (camp.noise == nz)].pivot(index="seed", columns="method", values="gain")
        for other in ("ax", "bofire", "random"):
            dd = (g["ax_saasbo"] - g[other]).dropna().to_numpy()
            bm = dd[boot_rng.integers(0, len(dd), (10000, len(dd)))].mean(axis=1)
            sa_rows.append({"benchmark": b_, "noise": nz, "versus": other, "n_pairs": len(dd), "gain_saasbo": g["ax_saasbo"].mean(), "gain_other": g[other].mean(),
                            "difference": dd.mean(), "ci_lo": np.percentile(bm, 2.5), "ci_hi": np.percentile(bm, 97.5), "saasbo_better": int((dd > 0).sum()), "wilcoxon_p": stats.wilcoxon(dd).pvalue})
sa = pd.DataFrame(sa_rows)
sa.to_csv(d / "saasbo_check.csv", index=False, float_format="%.4g")
own_sa = sa[[OWN[b_] == nz for b_, nz in zip(sa.benchmark, sa.noise)]].set_index(["benchmark", "versus"])
fx = lambda b_, o: f"{f2(own_sa.loc[(b_, o), 'difference'])}, 95\\% interval {f2(own_sa.loc[(b_, o), 'ci_lo'])} to {f2(own_sa.loc[(b_, o), 'ci_hi'])}"
sa_i = sa.set_index(["benchmark", "noise", "versus"])
fx_none = lambda b_, o: f"{f2(sa_i.loc[(b_, 'none', o), 'difference'])}, 95\\% interval {f2(sa_i.loc[(b_, 'none', o), 'ci_lo'])} to {f2(sa_i.loc[(b_, 'none', o), 'ci_hi'])}"
fm = lambda b_, o: f"{own_sa.loc[(b_, o), 'difference']:.2f} (95% interval {own_sa.loc[(b_, o), 'ci_lo']:.2f} to {own_sa.loc[(b_, o), 'ci_hi']:.2f})".replace("-", "\u2212")
imp = pd.read_csv(d / "importance.csv")
imp_info = json.loads((d / "importance.json").read_text())
fo = imp.sort_values("first_order", ascending=False)
top2, top4 = fo["first_order"].head(2).sum(), fo["first_order"].head(4).sum()
small = int((imp["total"] < 0.005).sum())
NAMES_TEX = {"alpha": "the Lookahead step size \\texttt{alpha}", "criterion": "the loss function (\\texttt{criterion})", "emb_scaler": "\\texttt{emb\\_scaler}", "epochs_step": "\\texttt{epochs\\_step}"}
names4 = [NAMES_TEX.get(k, "\\texttt{" + k.replace("_", "\\_") + "}") for k in fo["input"].head(4)]
v["SAASBO_PARAGRAPH"] = (
    "\n\nThe comparison with the 23-dimensional analytic function shows one way in which CrabNet's search space differs from a generic high-dimensional one. "
    "SAASBO assumes that only a few inputs matter. On CrabNet it did as well as default Ax (difference in gain paired by seed " + fx("crabnet", "ax") + ") "
    "and clearly better than random search (" + fx("crabnet", "random") + "), but not clearly better than BoFire (" + fx("crabnet", "bofire") + "; without noise " + fx_none("crabnet", "bofire") + "). "
    "On Styblinski-Tang, where all 23 inputs matter equally, it did worse than default Ax (" + fx("styblinski_tang", "ax") + ") and BoFire (" + fx("styblinski_tang", "bofire") + "), "
    "though still better than random search (" + fx("styblinski_tang", "random") + "). "
    f"The surrogate's MAE does depend mostly on a few inputs. Over {imp_info['n_first_order']:,} feasible random hyperparameter sets at \\texttt{{train\\_frac}} = 1, "
    f"{names4[0]} and {names4[1]} alone explain {100 * top2:.0f}\\% of its variance, and with {names4[2]} and {names4[3]} {100 * top4:.0f}\\% (first-order shares), "
    f"while {small} of the 23 inputs each have a total effect below 0.5\\%. For MAE, the 23 dimensions therefore behave like a problem with a few important inputs, which SAASBO is designed for."
)
v["SAASBO_RESPONSE"] = (
    " CrabNet does differ from the 23-dimensional analytic function in one respect. SAASBO, which assumes that only a few inputs matter, matched default Ax on CrabNet "
    "(difference in gain paired by seed " + fx("crabnet", "ax") + "), clearly beat random search (" + fx("crabnet", "random") + "), and was not clearly better than BoFire (" + fx("crabnet", "bofire") + "), while on Styblinski-Tang, where every input matters equally, "
    "it trailed default Ax (" + fx("styblinski_tang", "ax") + ") and BoFire (" + fx("styblinski_tang", "bofire") + "). "
    f"In line with this, four of CrabNet's 23 inputs explain {100 * top4:.0f}\\% of the variance of the surrogate's MAE."
)
v["SAASBO_MD"] = (
    "\n\n**SAASBO check.** SAASBO assumes that only a few inputs matter. Paired by seed (own noise), its gain minus that of default Ax is " + fm("crabnet", "ax") + " on CrabNet and "
    + fm("styblinski_tang", "ax") + " on Styblinski-Tang, where every input matters equally; minus BoFire " + fm("crabnet", "bofire") + " and " + fm("styblinski_tang", "bofire") + "; minus random "
    + fm("crabnet", "random") + " and " + fm("styblinski_tang", "random") + ". "
    f"The surrogate's MAE depends mostly on a few inputs: {fo['input'].iloc[0]} and {fo['input'].iloc[1]} explain {100 * top2:.0f}% of its variance and, with {fo['input'].iloc[2]} and {fo['input'].iloc[3]}, {100 * top4:.0f}% "
    f"(first-order shares over {imp_info['n_first_order']:,} feasible random sets at train_frac = 1; all first-order shares sum to {100 * imp_info['first_order_sum']:.0f}%), and {small} of the 23 inputs have total effects below 0.5% each. "
    "Table: `results/saasbo_check.csv` and `results/importance.csv`."
)
checks["SAASBO matches default Ax on CrabNet (interval includes 0)"] = bool(own_sa.loc[("crabnet", "ax"), "ci_lo"] <= 0 <= own_sa.loc[("crabnet", "ax"), "ci_hi"])
checks["SAASBO beats random on CrabNet (interval above 0)"] = bool(own_sa.loc[("crabnet", "random"), "ci_lo"] > 0)
checks["SAASBO not clearly better than BoFire on CrabNet with the measured noise (interval includes 0)"] = bool(own_sa.loc[("crabnet", "bofire"), "ci_lo"] <= 0 <= own_sa.loc[("crabnet", "bofire"), "ci_hi"])
checks["SAASBO beats BoFire on CrabNet without noise (interval above 0)"] = bool(sa_i.loc[("crabnet", "none", "bofire"), "ci_lo"] > 0)
checks["SAASBO trails default Ax and BoFire on Styblinski-Tang (intervals below 0)"] = bool(own_sa.loc[("styblinski_tang", "ax"), "ci_hi"] < 0 and own_sa.loc[("styblinski_tang", "bofire"), "ci_hi"] < 0)
checks["SAASBO beats random on Styblinski-Tang (interval above 0)"] = bool(own_sa.loc[("styblinski_tang", "random"), "ci_lo"] > 0)
checks["four inputs explain at least 80% of the MAE variance (as rounded in the text)"] = bool(round(100 * top4) >= 80)
for k, ok in checks.items():
    if not ok:
        print("WARNING, claim no longer holds, rewrite the text:", k, file=sys.stderr)

# multi-fidelity and multi-objective tests (collect_mfmo of optimizer_benchmark.py,
# results/crabnet_mf_*, crabnet_mo_*): text once every strategy has its 20 campaigns;
# BoFire's multi-fidelity strategy is described once its 20 campaigns are complete too
if (d / "crabnet_mf_mo.json").exists():
    mi = json.loads((d / "crabnet_mf_mo.json").read_text())
    n_mf, n_mo = mi["campaigns"]["crabnet_mf"], mi["campaigns"]["crabnet_mo"]
    complete = all(n_mf.get(m, 0) == 20 for m in ("random", "bofire", "hyperband", "tpe_hyperband", "screen"))
    complete &= all(n_mo.get(m, 0) == 20 for m in ("random", "sobol", "nsga2", "bofire_mobo"))
    with_mfbo = n_mf.get("bofire_mf", 0) == 20
else:
    complete = with_mfbo = False
if complete:
    smf_all = pd.read_csv(d / "crabnet_mf_summary.csv")
    smf = smf_all[smf_all.score == "recommended_mae"].set_index("method")
    sfd = smf_all[smf_all.score == "best_found_mae"].set_index("method")
    smo = pd.read_csv(d / "crabnet_mo_summary.csv").set_index("method")
    cmf = pd.read_csv(d / "crabnet_mf_campaigns.csv").groupby("method").mean(numeric_only=True)
    mev = pd.read_csv(d / "crabnet_mf_mo_evaluations.csv.gz", usecols=["test", "method", "seed", "trial", "train_frac", "noise_free_runtime_s"])
    # cost of a run at train_frac = 1/9 and 1/3 relative to the same set at 1 (Optuna
    # trials that reached all three rungs)
    rungs = mev[mev.method.isin(["hyperband", "tpe_hyperband"])].pivot_table(index=["method", "seed", "trial"], columns="train_frac", values="noise_free_runtime_s").dropna()
    r9 = (rungs.iloc[:, 0] / rungs.iloc[:, 2]).median()
    r3 = (rungs.iloc[:, 1] / rungs.iloc[:, 2]).median()
    mae = lambda t, m: f"{t.loc[m, 'mean']:.3f}"
    dif = lambda t, m, b="random": f"{t.loc[m, f'minus_{b}']:.3f}~eV, 95\\% interval {t.loc[m, f'minus_{b}_ci_lo']:.3f} to {t.loc[m, f'minus_{b}_ci_hi']:.3f}".replace("-0", "$-$0")
    hv = lambda m: f"{smo.loc[m, 'mean']:.2f}"
    hvci = lambda m: f"{smo.loc[m, 'ci_lo']:.2f} to {smo.loc[m, 'ci_hi']:.2f}"
    n_full = lambda m: f"{cmf.loc[m, 'evaluations_train_frac_1']:.0f}"
    ref = mi["hv_reference_point"]
    mfbo_clause = ("; BoFire's multi-fidelity strategy~\\cite{Kandasamy2016_MFGPUCB,Folch2023_MFBO} chose among all three fidelities" if with_mfbo else "")
    mfbo_clause += ("; and a two-stage screening baseline ran random sets at \\texttt{train\\_frac} = 1/9 until half the budget was spent, then ran them at full fidelity in order of their MAE at 1/9")
    # measured agreement between fidelities (paired runs, revision/paired_fidelity/measured.json)
    pmj = json.loads((Path(__file__).resolve().parents[2] / "paired_fidelity" / "measured.json").read_text())
    pm, pm_cost = pmj["groups"], pmj["a100_cost"]
    pv = lambda g, f, k: f"{pm[g][f][k]['value']:.2f}"
    mfbo_sentence = mfbo_fail_response = ""
    versus = lambda lo, hi: "worse than" if lo > 0 else ("better than" if hi < 0 else "no better than")
    vs = lambda t, m: versus(t.loc[m, "minus_random_ci_lo"], t.loc[m, "minus_random_ci_hi"])
    name = {"screen": "two-stage screening", "hyperband": "Hyperband", "tpe_hyperband": "TPE with Hyperband", "bofire_mf": "BoFire's multi-fidelity strategy"}
    join = lambda xs: " and ".join(xs) if len(xs) < 3 else ", ".join(xs[:-1]) + ", and " + xs[-1]
    if with_mfbo:
        steps = mev[(mev.method == "bofire_mf")].groupby("seed").apply(lambda g: g.iloc[10:], include_groups=False)
        share9 = (steps.train_frac < 0.2).mean()
        # campaigns that stopped with a model-fitting error keep their last recommendation;
        # the others, paired by seed with random search (2,000 bootstrap resamples)
        cb = pd.read_csv(d / "crabnet_mf_campaigns.csv")
        bmf = cb[cb.method == "bofire_mf"].set_index("seed")
        rnd = cb[cb.method == "random"].set_index("seed")["recommended_mae"]
        fail, okb = bmf[bmf.failed_after.notna()], bmf[bmf.failed_after.isna()]
        n_fail = len(fail)
        fail_text = ""
        if n_fail:
            spent = fail.total_cost_s / mi["budget_B_s"]
            dd = (okb.recommended_mae - rnd[okb.index]).to_numpy()
            db = dd[np.random.default_rng(0).integers(0, len(dd), (2000, len(dd)))].mean(axis=1)
            ok_lo, ok_hi = np.percentile(db, [2.5, 97.5])
            sg = lambda x: f"{x:.3f}".replace("-", "$-$")
            share = f"{100 * spent.min():.0f}\\%" if n_fail == 1 else f"{100 * spent.min():.0f}\\% to {100 * spent.max():.0f}\\%"
            these = "this campaign by the set it recommended when it stopped" if n_fail == 1 else "these campaigns by the set they recommended when they stopped"
            fail_text = (f" In {n_fail} of its 20 campaigns, its Gaussian process model could not be fit (BoTorch's \\texttt{{ModelFittingError}}; in the campaigns we replayed, every one of the 50 fitting attempts gave a covariance matrix that was not positive definite) after {share} of the budget had been spent; "
                         f"we scored {these}. The {len(okb)} campaigns that spent the whole budget did {versus(ok_lo, ok_hi)} random search on the same seeds "
                         f"({okb.recommended_mae.mean():.3f} against {rnd[okb.index].mean():.3f}~eV; difference {sg(dd.mean())}~eV, 95\\% interval {sg(ok_lo)} to {sg(ok_hi)}).")
            mfbo_fail_response = (f" In {n_fail} of its 20 campaigns its Gaussian process model could not be fit after {share} of the budget had been spent; "
                                  f"we scored {these}, and the {len(okb)} campaigns that spent the whole budget did {versus(ok_lo, ok_hi)} random search.")
        mfbo_sentence = (f" BoFire's multi-fidelity strategy proposes a set by optimizing its acquisition function at full fidelity and runs it at the cheapest fidelity at which its model's predicted standard deviation exceeds 10\\% of the spread of all observed values" + ("; with 23 inputs, the model is rarely more certain than that at \\texttt{train\\_frac} = 1/9" if share9 > 0.8 else "") + ". "
                         f"It ran {100 * share9:.0f}\\% of its proposals at \\texttt{{train\\_frac}} = 1/9, so its recommendation rested on about {n_full('bofire_mf')} full-fidelity runs per campaign, "
                         f"and it did {vs(smf, 'bofire_mf')} random search (Table~\\ref{{tab:mf}})." + fail_text)
    # each multi-fidelity method against random search at full fidelity, paired by seed
    mf3 = ["screen", "hyperband", "tpe_hyperband"]
    better3 = [m for m in mf3 if vs(smf, m) == "better than"]
    rest3 = [m for m in mf3 if m not in better3]
    mf_all = mf3 + ["bofire_mf"] * with_mfbo
    better_all = [m for m in mf_all if vs(smf, m) == "better than"]
    gain = ("At this budget, none of these three methods beat random search at full fidelity." if not better3 else
            "At this budget, all three beat random search at full fidelity." if not rest3 else
            f"At this budget, {join([name[m] for m in better3])} beat random search at full fidelity, and {join([name[m] for m in rest3])} did not.")
    closing_mf = (f"{join([name[m] for m in better_all])} beat random search at full fidelity" + (f", while {join([name[m] for m in mf_all if m not in better_all])} did not" if len(better_all) < len(mf_all) else "")
                  if better_all else "none of the multi-fidelity methods we tested beat random search at full fidelity")
    n9 = lambda m: f"{cmf.loc[m, 'evaluations_train_frac_1_9']:.0f}"
    # what the cheap runs offer, from the paired runs (revision/paired_fidelity/measured.json)
    k9 = pm_cost["random"]["1/9"]["median_ratio"]
    why_sentence = (f" The paired runs (Figure~\\ref{{fig:fidelity}}) show what the cheap runs offer: one run at \\texttt{{train\\_frac}} = 1/9 ranks random sets as at full fidelity with Spearman $\\rho = {pv('random', '1/9', 'single_run_spearman')}$, "
                    f"but the set means at 1/9 rank the good sets only with $\\rho = {pv('good', '1/9', 'spearman')}$, and over the random sets a run at 1/9 costs a median {k9:.2f} of one at full fidelity.")
    # the same test at three times the budget (results/crabnet_mf3x_summary.csv; every
    # strategy but BoFire's multi-fidelity one, which would not finish in time)
    mf3x_response = ""
    has3 = False
    if (d / "crabnet_mf3x_summary.csv").exists():
        s3 = pd.read_csv(d / "crabnet_mf3x_summary.csv")
        s3 = s3[s3.score == "recommended_mae"].set_index("method")
        has3 = all(m in s3.index and s3.loc[m, "n_campaigns"] == 20 for m in ["random", "bofire"] + mf3)
    name3 = {**name, "bofire": "BoFire at full fidelity"}
    if has3:
        b3 = [m for m in ["bofire"] + mf3 if vs(s3, m) == "better than"]
        best3 = s3.loc[["bofire"] + mf3, "mean"].idxmin()
        at3 = (f"{join([name3[m] for m in b3])} beat random search" if b3 else "none of them beat random search") + f", and {name3[best3]} reached the lowest MAE"
        mf3x_response = f" At three times the budget, {at3} ({mae(s3, best3)} against {mae(s3, 'random')}~eV for random search)."
    # the text keeps one takeaway per budget; every difference is in the table (tab:mf)
    B = mi["budget_B_gpu_hours"]
    b1 = [m for m in ["bofire"] + mf3 + ["bofire_mf"] * with_mfbo if vs(smf, m) == "better than"]
    gain1 = lambda m: -smf.loc[m, "minus_random"]
    little = bool(b1) and all(gain1(m) < 0.05 * smf.loc["random", "mean"] for m in b1)
    if len(b1) == 1:
        beat1 = f"{name3[b1[0]]} was the only strategy that beat random search at full fidelity (by {gain1(b1[0]):.3f}~eV, {100 * gain1(b1[0]) / smf.loc['random', 'mean']:.0f}\\% of its MAE; Figure~\\ref{{fig:mfmo}}a)"
    elif b1:
        beat1 = f"{join([name3[m] for m in b1])} beat random search at full fidelity (Figure~\\ref{{fig:mfmo}}a)"
    else:
        beat1 = "no strategy beat random search at full fidelity (Figure~\\ref{fig:mfmo}a)"
    mf_result = ((f"We repeated the test at three times the budget ({3 * B:.1f} GPU hours) for every strategy but BoFire's multi-fidelity one. " if has3 else "")
                 + "Table~\\ref{tab:mf} gives the results. " + ("The cheap runs helped, but only a little. " if little else "")
                 + f"At {B:.1f} GPU hours, {beat1}.")
    if has3:
        b3m = [m for m in mf3 + ["bofire"] if vs(s3, m) == "better than"]
        mf_result += (f" At {3 * B:.1f} GPU hours, " + (f"{join([name3[m] for m in b3m])} beat it" if b3m else "no strategy beat it")
                      + f", and {name3[best3]} reached the lowest MAE ({-s3.loc[best3, 'minus_random']:.3f}~eV below random search).")
    # the table: mean MAE of the recommended set and its difference from random search, both budgets
    dt = lambda t, m: f"{t.loc[m, 'minus_random']:.3f} ({t.loc[m, 'minus_random_ci_lo']:.3f} to {t.loc[m, 'minus_random_ci_hi']:.3f})".replace("-", "$-$")
    labels = {"bofire": "BoFire", "screen": "Two-stage screening", "hyperband": "Hyperband", "tpe_hyperband": "TPE with Hyperband", "bofire_mf": "BoFire, multi-fidelity"}
    rows = [f"Random search & {mae(smf, 'random')} & & {mae(s3, 'random') if has3 else ''} & \\\\"]
    for m in ["bofire"] + mf3 + ["bofire_mf"] * with_mfbo:
        tail = f"{mae(s3, m)} & {dt(s3, m)}" if has3 and m in s3.index else "&"
        rows.append(f"{labels[m]} & {mae(smf, m)} & {dt(smf, m)} & {tail} \\\\")
    runs1 = (f"random search ran {n_full('random')} sets at full fidelity per campaign, BoFire {n_full('bofire')}, two-stage screening {n_full('screen')} (after about {n9('screen')} at \\texttt{{train\\_frac}} = 1/9), "
             f"Hyperband {n_full('hyperband')}, TPE with Hyperband {n_full('tpe_hyperband')}" + (f", and BoFire's multi-fidelity strategy {n_full('bofire_mf')}" if with_mfbo else ""))
    bf = lambda m: (f"{sfd.loc[m, 'minus_random']:.3f}", f"{sfd.loc[m, 'minus_random_ci_lo']:.3f} to {sfd.loc[m, 'minus_random_ci_hi']:.3f}")
    (h1, h2), (t1, t2) = bf("hyperband"), bf("tpe_hyperband")
    anyfid = (f"Scored instead by the best set each campaign ran at any fidelity, which an optimizer could identify only by running it at full fidelity, Hyperband and TPE with Hyperband differ from random search by "
              f"{h1} ({h2}) and {t1}~eV ({t2}) at {B:.1f} GPU hours.").replace("-0", "$-$0")
    v["MF_TABLE"] = (
        "\\begin{table}[h]\n\\caption{Multi-fidelity test on the CrabNet surrogate (20 campaigns per strategy): noise-free MAE at \\texttt{train\\_frac} = 1 of the set each campaign would recommend, mean over campaigns, "
        f"and its difference from random search at full fidelity, paired by seed, with 95\\% bootstrap intervals, at budgets of {B:.1f}" + (f" and {3 * B:.1f}" if has3 else "") + " A100 GPU hours. "
        + ("BoFire's multi-fidelity strategy ran at the smaller budget only. " if has3 and with_mfbo else "")
        + f"At {B:.1f} GPU hours, {runs1}. {anyfid}}}\\label{{tab:mf}}\n"
        "\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
        f" & \\multicolumn{{2}}{{c}}{{{B:.1f} GPU hours}} & \\multicolumn{{2}}{{c}}{{{3 * B:.1f} GPU hours}} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\n"
        "Strategy & MAE (eV) & Minus random (eV) & MAE (eV) & Minus random (eV) \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}"
    )
    screen_both = has3 and vs(smf, "screen") == "better than" and vs(s3, "screen") == "better than"
    closing_both = ("two-stage screening beat random search at full fidelity at both budgets, though by little, Bayesian optimization at full fidelity did best at the larger budget"
                    if screen_both and best3 == "bofire" and little else f"{closing_mf} at this budget")
    mo_best = bool(smo.loc["bofire_mobo", "ci_lo"] > smo.drop("bofire_mobo")["mean"].max())
    closing_mo = ("Bayesian optimization mapped the trade-off between accuracy and runtime better than the evolutionary and space-filling strategies" if mo_best else
                  f"BoFire's multi-objective strategy reached {hv('bofire_mobo')} of the best known hypervolume, against {hv('random')} for random search")
    v["NEW_TESTS_PARAGRAPH"] = (
        "The single-objective campaigns leave out the fidelity parameter and the trade-off, so we ran two further tests on the surrogate (Figure~\\ref{fig:mfmo}), "
        "each with 20 campaigns per strategy and matched seeds, the measured noise on both MAE and runtime, and noise-free scoring. "
        f"In the multi-fidelity test, every evaluation was charged the A100 runtime the surrogate predicts for it, and each campaign could spend {mi['budget_B_gpu_hours']:.1f} GPU hours, "
        f"the cost of 50 full-fidelity runs of median runtime ({mi['median_runtime_s_train_frac_1']:.0f}~s for random hyperparameter sets). "
        "Random search and BoFire ran at \\texttt{train\\_frac} = 1. Hyperband~\\cite{Li2018_Hyperband} and TPE~\\cite{Bergstra2011_TPE} with Hyperband, a Bayesian method in the style of BOHB~\\cite{Falkner2018_BOHB}, "
        f"both from Optuna~\\cite{{Akiba2019_Optuna}}, also ran at \\texttt{{train\\_frac}} = 1/9 and 1/3, where the surrogate charged a run a median {100 * r9:.0f}\\% and {100 * r3:.0f}\\% of the same set at full fidelity (over the sets the two methods ran at all three fidelities; the paired runs measured {100 * pm_cost['random']['1/9']['median_ratio']:.0f}\\% and {100 * pm_cost['random']['1/3']['median_ratio']:.0f}\\% for the random sets){mfbo_clause}. "
        "Each campaign was scored by the noise-free MAE at \\texttt{train\\_frac} = 1 of the set it would recommend, its best observation at the highest fidelity it had run. "
        + mf_result + "\n\n" + v["MF_TABLE"] + "\n\n" + (mfbo_sentence.strip() + why_sentence if with_mfbo else why_sentence.strip()) + "\n\n"
        "In the multi-objective test, the strategies minimized MAE and runtime at \\texttt{train\\_frac} = 1 for 50 evaluations. "
        f"We scored the hypervolume of the noise-free points each campaign found, in MAE and $\\log_{{10}}$ runtime, as a share of that of the best front known (from the surrogate at the {mi['deposited_sets_feasible']:,} feasible deposited sets and every point evaluated in the test), "
        f"with the reference point fixed at {ref['mae_eV']:.2f}~eV and {10 ** ref['log10_runtime_s']:.0f}~s, the worst values of the deposited sets' front plus 10\\% of its range. "
        f"BoFire's multi-objective strategy, with its default qLogNEHVI acquisition~\\cite{{Daulton2021_NEHVI,Ament2023_LogEI}}, reached {hv('bofire_mobo')} of the best known hypervolume (95\\% interval {hvci('bofire_mobo')}), "
        f"against {hv('random')} for random search, {hv('sobol')} for Sobol and {hv('nsga2')} for NSGA-II~\\cite{{Deb2002_NSGA2}} with a population of 10, five generations in 50 evaluations "
        f"(BoFire minus random search, paired by seed: {-smo.loc['random', 'minus_bofire_mobo']:.2f}, 95\\% interval {-smo.loc['random', 'minus_bofire_mobo_ci_hi']:.2f} to {-smo.loc['random', 'minus_bofire_mobo_ci_lo']:.2f}; Figure~\\ref{{fig:mfmo}}b).\n\n"
    )
    v["NEW_TESTS_CLOSING"] = f". The two further tests use the last two features. In them, {closing_both}, and {closing_mo}."
    v["NEW_TESTS_FIGURE"] = (
        "\n\\begin{figure}[h]\n\\centering\n\\includegraphics[width=\\linewidth]{optimizer_crabnet_mf_mo.pdf}\n"
        "\\caption{Multi-fidelity and multi-objective tests on the CrabNet surrogate (20 campaigns per strategy, measured noise on MAE and runtime, noise-free scoring). "
        f"(a) Noise-free MAE at \\texttt{{train\\_frac}} = 1 of the set each campaign would recommend, against the A100 time it has spent, up to a budget of {mi['budget_B_gpu_hours']:.1f} GPU hours "
        "(50 full-fidelity runs of median runtime); mean over campaigns, band: standard error. "
        "Random search and BoFire at full fidelity run at \\texttt{train\\_frac} = 1; screening runs random sets at 1/9 and then the best of them at 1; Hyperband"
        + (", TPE with Hyperband, and BoFire's multi-fidelity strategy" if with_mfbo else " and TPE with Hyperband") + " also run at 1/9 and 1/3"
        + ((f"; the {n_fail} campaigns of BoFire's multi-fidelity strategy whose model could not be fit keep their last recommendation up to the budget. " if n_fail > 1 else "; the campaign of BoFire's multi-fidelity strategy whose model could not be fit keeps its last recommendation up to the budget. ") if with_mfbo and n_fail else ". ")
        + f"The dotted line marks {v['CRAB_REF_WHAT']} ({v['CRAB_REF']}~eV). "
        "(b) Noise-free MAE against runtime at \\texttt{train\\_frac} = 1 after 50 evaluations: the evaluated points (dots) and front (line) of the campaign with the median hypervolume for each strategy, "
        "and the best front known from the surrogate at the deposited sets and all evaluated points (grey). The legend gives the mean hypervolume as a share of the best front's.}\n"
        "\\label{fig:mfmo}\n\\end{figure}\n"
    )
    v["NEW_TESTS_RESPONSE"] = (
        " Two further tests use the fidelity parameter and the trade-off between accuracy and runtime (Section 4, Figure 7). "
        f"With every evaluation charged its predicted A100 runtime and a budget of {mi['budget_B_gpu_hours']:.1f} GPU hours, {closing_mf} (details in our answer on the fidelity parameter above). "
        f"With MAE and runtime as two objectives, BoFire's multi-objective Bayesian optimization reached {hv('bofire_mobo')} of the best known hypervolume after 50 evaluations, "
        f"against {hv('random')} for random search, {hv('sobol')} for Sobol and {hv('nsga2')} for NSGA-II."
    )
    v["NEW_TESTS_MF_RESPONSE"] = (
        "\n\nWe also tested whether optimizers can exploit the fidelity parameter (Section 4, Table 4, Figure 7a), on the surrogate chosen with the paired runs. Every evaluation was charged the A100 runtime the surrogate predicts for it, and each campaign could spend "
        f"{mi['budget_B_gpu_hours']:.1f} GPU hours, the cost of 50 typical full-fidelity runs (20 campaigns per strategy, measured noise, noise-free scoring of the set each campaign would recommend). "
        f"Against random search at full fidelity ({mae(smf, 'random')}~eV), a two-stage screening baseline (random sets at \\texttt{{train\\_frac}} = 1/9 for half the budget, then the best of them at full fidelity) reached {mae(smf, 'screen')}~eV, "
        f"Hyperband and TPE with Hyperband (Optuna), which also run at 1/9 and 1/3, reached {mae(smf, 'hyperband')} and {mae(smf, 'tpe_hyperband')}~eV, and Bayesian optimization at full fidelity {mae(smf, 'bofire')}~eV. {gain}"
        + (f" BoFire's multi-fidelity strategy ran {100 * share9:.0f}\\% of its proposals at \\texttt{{train\\_frac}} = 1/9, so its recommendation rested on about {n_full('bofire_mf')} full-fidelity runs per campaign, "
           f"and it did {vs(smf, 'bofire_mf')} random search ({mae(smf, 'bofire_mf')}~eV)." + mfbo_fail_response if with_mfbo else "")
        + mf3x_response + " The fidelity parameter is therefore defined, measured with paired runs (Figure 3), and tested with multi-fidelity optimizers (Figure 7a)."
    )
    v["NEW_TESTS_MD"] = (
        "\n\n**Multi-fidelity and multi-objective tests (20 campaigns per strategy).** "
        f"Multi-fidelity, budget {mi['budget_B_gpu_hours']:.1f} A100 GPU hours per campaign (50 x the median full-fidelity runtime of random sets, {mi['median_runtime_s_train_frac_1']:.0f} s): noise-free MAE at train_frac = 1 of the recommended set "
        f"{mae(smf, 'random')} eV for random search and {mae(smf, 'bofire')} eV for BoFire at train_frac = 1, {mae(smf, 'screen')} eV for two-stage screening, {mae(smf, 'hyperband')} eV for Hyperband and {mae(smf, 'tpe_hyperband')} eV for TPE with Hyperband"
        + (f", {mae(smf, 'bofire_mf')} eV for BoFire's multi-fidelity strategy" if with_mfbo else "")
        + f"; in the surrogate, a run at train_frac = 1/9 or 1/3 costs a median {100 * r9:.0f}% or {100 * r3:.0f}% of the same set at 1 (sets that Hyperband and TPE with Hyperband ran at all three fidelities; measured on the A100 for the random paired sets, {100 * pm_cost['random']['1/9']['median_ratio']:.0f}% and {100 * pm_cost['random']['1/3']['median_ratio']:.0f}%). "
        + (f"{n_fail} of the 20 campaigns of BoFire's multi-fidelity strategy stopped with ModelFittingError and kept the last recommendation. " if with_mfbo and n_fail else "")
        + f"Multi-objective (MAE and log10 runtime, 50 evaluations): share of the best known hypervolume {hv('bofire_mobo')} for BoFire MOBO, {hv('random')} for random search, {hv('sobol')} for Sobol and {hv('nsga2')} for NSGA-II "
        f"(reference point {ref['mae_eV']:.3f} eV and {10 ** ref['log10_runtime_s']:.0f} s). Tables: `results/crabnet_mf_summary.csv`, `results/crabnet_mo_summary.csv`."
    )
    checks["BoFire MOBO has the highest mean hypervolume, its interval above the others' means"] = mo_best
    # the introduction and the Usage Notes state these two
    checks["screening beat random search at both budgets (introduction, Usage Notes)"] = bool(mf3x_response) and vs(smf, "screen") == "better than" and vs(s3, "screen") == "better than"
    checks["BoFire at full fidelity has the lowest MAE at three times the budget (introduction, Usage Notes)"] = bool(mf3x_response) and best3 == "bofire"
    checks["the cheap runs helped only a little (some strategy beat random search at the smaller budget, each by less than 5% of its MAE)"] = little
    for k in list(checks)[-4:]:
        if not checks[k]:
            print("WARNING, claim no longer holds, rewrite the text:", k, file=sys.stderr)

# text that later analyses add (multi-fidelity and multi-objective tests)
here = Path(__file__).resolve().parent.parent
for k in ("SAASBO_PARAGRAPH", "SAASBO_RESPONSE", "SAASBO_MD", "NEW_TESTS_PARAGRAPH", "NEW_TESTS_RESPONSE", "NEW_TESTS_FIGURE", "NEW_TESTS_MF_RESPONSE", "NEW_TESTS_MD"):
    v.setdefault(k, "")
v.setdefault("NEW_TESTS_CLOSING", ", which these single-objective campaigns at full fidelity did not use.")
v["SECTION4_FIGURES"] = "Figures 5 to 7" if complete else "Figures 5 and 6"
v["FEATURE_TABLE"] = "\n".join(l for l in (here / "feature_table.tex").read_text().splitlines() if not l.startswith("%"))
(d / "text_values.json").write_text(json.dumps({"campaigns_done": done, "values": {k: x for k, x in v.items() if k != "FEATURE_TABLE"}, "checks": checks}, indent=1))
filled = {}
for name in ("manuscript_section4_optimizers.tex", "response_reviewer2_utility.tex"):
    t = (here / "templates" / name).read_text()
    for k, x in v.items():
        t = t.replace("{{" + k + "}}", x)
    assert "{{" not in t.replace("\\graphicspath{{", ""), name
    (out / name).write_text(t)
    filled[name] = "\n".join(l for l in t.splitlines() if not l.startswith("%")).strip() + "\n"
# with a third argument (the manuscript folder), put the filled text into the manuscript
# (between the noise figure and Usage Notes) and the response letter (the answer to
# Reviewer 2's point on Olympus and particle packing)
if len(sys.argv) > 3:
    m = Path(sys.argv[3]) / "manuscript.tex"
    t = m.read_text()
    i = t.index("\\label{fig:noise}\n\\end{figure}\n") + len("\\label{fig:noise}\n\\end{figure}\n")
    j = t.index("\\section{Usage Notes}")
    m.write_text(t[:i] + "\n" + filled["manuscript_section4_optimizers.tex"] + "\n" + t[j:])
    r = Path(sys.argv[3]) / "revision" / "response-to-reviewers.tex"
    t = r.read_text()
    i = t.index("\\end{comment}", t.index("such as Olympus or the particle packing benchmark.")) + len("\\end{comment}\n")
    j = t.index("\\begin{comment}", i)
    t = t[:i] + filled["response_reviewer2_utility.tex"] + "\n" + t[j:]
    # the multi-fidelity test after the answer on the fidelity parameter (Reviewer 2)
    # (the end of the first paragraph of that answer)
    k = t.index("The claim of ``multi-fidelity'' is not convincingly substantiated")
    i = t.index("\n\n", t.index("\\response", k))
    j = t.index("\n\n\\begin{comment}", i)
    r.write_text(t[:i] + v["NEW_TESTS_MF_RESPONSE"] + t[j:])
print(json.dumps({k: x for k, x in v.items() if k != "FEATURE_TABLE"}, indent=1))
