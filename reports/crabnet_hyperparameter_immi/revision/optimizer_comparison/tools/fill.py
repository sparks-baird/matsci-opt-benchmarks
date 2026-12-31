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
# CrabNet reference value, rank-noise size and spread over the Sobol points (references.csv)
refs = pd.read_csv(d / "references.csv").set_index("benchmark").loc["crabnet"]
what = {"dataset_emulated_best": "the surrogate at the best deposited hyperparameter set", "study_best": "the best point found by any campaign", "sobol_16384_best": "the best of 16,384 Sobol points"}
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
v["RMS_BEST10"] = f"{(dev[best] ** 2).mean() ** 0.5:.3f}"
v["RMS_ALL"] = f"{(dev ** 2).mean() ** 0.5:.3f}"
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
checks = {
    "CrabNet separates less sharply than every Olympus benchmark (epsilon2)": bool(e["crabnet"] < e[OLY].min()),
    "CrabNet ranking agrees with the consensus of the others (rho >= 0.7)": bool(W["spearman_crabnet_vs_consensus_of_others"] >= 0.7),
    "BO gain on CrabNet below every 2- to 5-D benchmark": bool(bo["crabnet", "rank"] < min(bo[b, OWN[b]] for b in LOW)),
    "BO gain on CrabNet within 0.15 of HPLC or Styblinski-Tang": bool(min(abs(bo["crabnet", "rank"] - bo["hplc", "bnn"]), abs(bo["crabnet", "rank"] - bo["styblinski_tang", "gauss"])) <= 0.15),
    "best strategy on CrabNet closes only part of the gap (mean gain < 0.8)": bool(crab_best < 0.8),
    "rank and gauss noise give the same CrabNet ranking (rho >= 0.8)": bool(s["ranking_correlation_noise_vs_baseline"]["crabnet/rank_vs_gauss"]["spearman"] >= 0.8),
    "constant noise costs the picked point more than the measured noise": bool(pick["gauss"] > pick["rank"]),
    "the measured noise does not significantly change the best point found on CrabNet (every 95% interval includes 0)": bool(((crab_noise["ci_lo"] <= 0) & (crab_noise["ci_hi"] >= 0)).all()),
    "constant noise costs the model-based strategies' best point found more than the measured noise": bool(drop["gauss"] > drop["rank"]),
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
    "and better than BoFire (" + fx("crabnet", "bofire") + ") and random search (" + fx("crabnet", "random") + "). "
    "On Styblinski-Tang, where all 23 inputs matter equally, it did worse than default Ax (" + fx("styblinski_tang", "ax") + ") and BoFire (" + fx("styblinski_tang", "bofire") + "), "
    "though still better than random search (" + fx("styblinski_tang", "random") + "). "
    f"The surrogate's MAE does depend mostly on a few inputs. Over {imp_info['n_first_order']:,} feasible random hyperparameter sets at \\texttt{{train\\_frac}} = 1, "
    f"{names4[0]} and {names4[1]} alone explain {100 * top2:.0f}\\% of its variance, and with {names4[2]} and {names4[3]} {100 * top4:.0f}\\% (first-order shares), "
    f"while {small} of the 23 inputs each have a total effect below 0.5\\%. For MAE, the 23 dimensions therefore behave like a problem with a few important inputs, which SAASBO is designed for."
)
v["SAASBO_RESPONSE"] = (
    " CrabNet does differ from the 23-dimensional analytic function in one respect. SAASBO, which assumes that only a few inputs matter, matched default Ax on CrabNet "
    "(difference in gain paired by seed " + fx("crabnet", "ax") + ") and beat BoFire (" + fx("crabnet", "bofire") + "), while on Styblinski-Tang, where every input matters equally, "
    "it trailed default Ax (" + fx("styblinski_tang", "ax") + ") and BoFire (" + fx("styblinski_tang", "bofire") + "). "
    f"In line with this, four of CrabNet's 23 inputs explain {100 * top4:.0f}\\% of the variance of the surrogate's MAE."
)
v["SAASBO_MD"] = (
    "\n\n**SAASBO check.** SAASBO assumes that only a few inputs matter. Paired by seed (own noise), its gain minus that of default Ax is " + fm("crabnet", "ax") + " on CrabNet and "
    + fm("styblinski_tang", "ax") + " on Styblinski-Tang, where every input matters equally; minus BoFire " + fm("crabnet", "bofire") + " and " + fm("styblinski_tang", "bofire") + "; minus random "
    + fm("crabnet", "random") + " and " + fm("styblinski_tang", "random") + ". "
    f"The v2 surrogate's MAE depends mostly on a few inputs: {fo['input'].iloc[0]} and {fo['input'].iloc[1]} explain {100 * top2:.0f}% of its variance and, with {fo['input'].iloc[2]} and {fo['input'].iloc[3]}, {100 * top4:.0f}% "
    f"(first-order shares over {imp_info['n_first_order']:,} feasible random sets at train_frac = 1; all first-order shares sum to {100 * imp_info['first_order_sum']:.0f}%), and {small} of the 23 inputs have total effects below 0.5% each. "
    "Table: `results/saasbo_check.csv` and `results/importance.csv`."
)
checks["SAASBO matches default Ax on CrabNet (interval includes 0)"] = bool(own_sa.loc[("crabnet", "ax"), "ci_lo"] <= 0 <= own_sa.loc[("crabnet", "ax"), "ci_hi"])
checks["SAASBO beats BoFire and random on CrabNet (intervals above 0)"] = bool(own_sa.loc[("crabnet", "bofire"), "ci_lo"] > 0 and own_sa.loc[("crabnet", "random"), "ci_lo"] > 0)
checks["SAASBO trails default Ax and BoFire on Styblinski-Tang (intervals below 0)"] = bool(own_sa.loc[("styblinski_tang", "ax"), "ci_hi"] < 0 and own_sa.loc[("styblinski_tang", "bofire"), "ci_hi"] < 0)
checks["SAASBO beats random on Styblinski-Tang (interval above 0)"] = bool(own_sa.loc[("styblinski_tang", "random"), "ci_lo"] > 0)
checks["four inputs explain at least 80% of the MAE variance"] = bool(top4 >= 0.8)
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
    pm = json.loads((Path(__file__).resolve().parents[2] / "paired_fidelity" / "measured.json").read_text())["groups"]
    pv = lambda g, f, k: f"{pm[g][f][k]['value']:.2f}"
    mfbo_sentence = mfbo_fail_response = ""
    versus = lambda lo, hi: "worse than" if lo > 0 else ("better than" if hi < 0 else "no better than")
    if with_mfbo:
        steps = mev[(mev.method == "bofire_mf")].groupby("seed").apply(lambda g: g.iloc[10:], include_groups=False)
        share9 = (steps.train_frac < 0.2).mean()
        worse = smf.loc["bofire_mf", "minus_random_ci_lo"] > 0
        # campaigns that stopped with a model-fitting error keep their last recommendation;
        # the others, paired by seed with random search (2,000 bootstrap resamples)
        cb = pd.read_csv(d / "crabnet_mf_campaigns.csv")
        bmf = cb[cb.method == "bofire_mf"].set_index("seed")
        rnd = cb[cb.method == "random"].set_index("seed")["recommended_mae"]
        fail, okb = bmf[bmf.failed_after.notna()], bmf[bmf.failed_after.isna()]
        n_fail = len(fail)
        spent = fail.total_cost_s / mi["budget_B_s"]
        dd = (okb.recommended_mae - rnd[okb.index]).to_numpy()
        db = dd[np.random.default_rng(0).integers(0, len(dd), (2000, len(dd)))].mean(axis=1)
        ok_lo, ok_hi = np.percentile(db, [2.5, 97.5])
        ok_cmp = versus(ok_lo, ok_hi)
        fail_text = (f" In {n_fail} of its 20 campaigns, its Gaussian process model could not be fit (BoTorch's \\texttt{{ModelFittingError}}) after {100 * spent.min():.0f}\\% to {100 * spent.max():.0f}\\% of the budget had been spent; "
                     f"we scored these campaigns by the set they recommended when they stopped. The {len(okb)} campaigns that spent the whole budget also did {ok_cmp} random search on the same seeds "
                     f"({okb.recommended_mae.mean():.3f} against {rnd[okb.index].mean():.3f}~eV; difference {dd.mean():.3f}~eV, 95\\% interval {ok_lo:.3f} to {ok_hi:.3f}).") if n_fail else ""
        mfbo_sentence = (f" BoFire's multi-fidelity strategy proposes a set by optimizing its acquisition function at full fidelity and runs it at the lowest fidelity at which its model's predicted standard deviation exceeds a fixed threshold. "
                         f"It ran {100 * share9:.0f}\\% of its proposals at \\texttt{{train\\_frac}} = 1/9, so its recommendation rested on about {n_full('bofire_mf')} full-fidelity runs per campaign, "
                         f"and it did {'worse than' if worse else 'no better than'} random search ({mae(smf, 'bofire_mf')}~eV; {dif(smf, 'bofire_mf')})." + fail_text)
        mfbo_fail_response = (f" In {n_fail} of its 20 campaigns its Gaussian process model could not be fit after {100 * spent.min():.0f}\\% to {100 * spent.max():.0f}\\% of the budget had been spent; "
                              f"these campaigns were scored by the set they recommended when they stopped, and the {len(okb)} campaigns that spent the whole budget also did {ok_cmp} random search.") if n_fail else ""
    # why the cheap runs did not help (fidelity_agreement mode of optimizer_benchmark.py):
    # how well one noisy run at train_frac = 1/9 and 1/3 ranks random sets by their
    # noise-free MAE at train_frac = 1, over all sets and among the best tenth
    fa = pd.read_csv(d / "fidelity_agreement.csv", dtype={"train_frac": str}).set_index("train_frac")
    fa_n = json.loads((d / "fidelity_agreement.json").read_text())["n_sets"]
    rho = lambda tf, c: f"{fa.loc[tf, c]:.2f}"
    n_full_mf = f"about {n_full('hyperband')} per campaign for the Hyperband methods" + (f" and {n_full('bofire_mf')} for BoFire's multi-fidelity strategy" if with_mfbo else "")
    why_sentence = (f" The data suggest two reasons. First, the cheap runs separate good hyperparameter sets from poor ones but rank the good ones poorly: over {fa_n:,} random feasible sets, "
                    f"the MAE observed in one run at \\texttt{{train\\_frac}} = 1/9 and 1/3 ranks the sets by their noise-free MAE at full fidelity with Spearman $\\rho = {rho('1/9', 'spearman_all_observed')}$ and ${rho('1/3', 'spearman_all_observed')}$, "
                    f"but among the best tenth of the sets only with $\\rho = {rho('1/9', 'spearman_best_tenth_observed')}$ and ${rho('1/3', 'spearman_best_tenth_observed')}$, against ${rho('1', 'spearman_best_tenth_observed')}$ for one noisy run at full fidelity. "
                    f"Second, screening at low fidelity leaves few full-fidelity runs to compare the good sets: {n_full_mf}, against {n_full('random')} for random search. "
                    "Profiting from the cheap runs at this budget is therefore an open challenge that the benchmark poses for multi-fidelity methods.")
    why_response = (f" The data suggest why the cheap runs did not help: one run at \\texttt{{train\\_frac}} = 1/9 or 1/3 ranks the good hyperparameter sets poorly (Spearman correlation with the full-fidelity MAE "
                    f"{rho('1/9', 'spearman_best_tenth_observed')} and {rho('1/3', 'spearman_best_tenth_observed')} among the best tenth of {fa_n:,} random sets, against {rho('1/9', 'spearman_all_observed')} and {rho('1/3', 'spearman_all_observed')} over all of them), "
                    "and screening at low fidelity leaves few full-fidelity runs to compare the good sets.")
    v["NEW_TESTS_PARAGRAPH"] = (
        "The single-objective campaigns leave out the fidelity parameter and the trade-off, so we ran two further tests on the surrogates (Figure~\\ref{fig:mfmo}), "
        "each with 20 campaigns per strategy and matched seeds, the measured noise on both MAE and runtime, and noise-free scoring. "
        f"In the multi-fidelity test, every evaluation was charged the A100 runtime the surrogate predicts for it, and each campaign could spend {mi['budget_B_gpu_hours']:.1f} GPU hours, "
        f"the cost of 50 full-fidelity runs of median runtime ({mi['median_runtime_s_train_frac_1']:.0f}~s for random hyperparameter sets). "
        "Random search and BoFire ran at \\texttt{train\\_frac} = 1. Hyperband~\\cite{Li2018_Hyperband} and TPE~\\cite{Bergstra2011_TPE} with Hyperband, a Bayesian method in the style of BOHB~\\cite{Falkner2018_BOHB}, "
        f"both from Optuna~\\cite{{Akiba2019_Optuna}}, also ran at \\texttt{{train\\_frac}} = 1/9 and 1/3, where a run cost a median {100 * r9:.0f}\\% and {100 * r3:.0f}\\% of the same set at full fidelity{mfbo_clause}. "
        "Each campaign was scored by the noise-free MAE at \\texttt{train\\_frac} = 1 of the set it would recommend, its best observation at the highest fidelity it had run. "
        f"The cheap runs did not pay off at this budget (Figure~\\ref{{fig:mfmo}}a). Hyperband ({mae(smf, 'hyperband')}~eV) and TPE with Hyperband ({mae(smf, 'tpe_hyperband')}~eV) did no better than random search at full fidelity "
        f"({mae(smf, 'random')}~eV; differences paired by seed {dif(smf, 'hyperband')}, and {dif(smf, 'tpe_hyperband')}). "
        f"Scoring instead the best set each campaign ran at any fidelity, which an optimizer could identify only by running it at full fidelity, gave the same result ({dif(sfd, 'hyperband')}, and {dif(sfd, 'tpe_hyperband')}). "
        + (f"BoFire at full fidelity was the only strategy that beat random search ({mae(smf, 'bofire')}~eV; {dif(smf, 'bofire')})." if smf.loc["bofire", "minus_random_ci_hi"] < 0 else
           f"No strategy clearly beat random search: BoFire at full fidelity came closest ({mae(smf, 'bofire')}~eV; {dif(smf, 'bofire')}).")
        + "\n\n" + (mfbo_sentence.strip() + why_sentence if with_mfbo else why_sentence.strip()) + "\n\n"
        "In the multi-objective test, the strategies minimized MAE and runtime at \\texttt{train\\_frac} = 1 for 50 evaluations. "
        f"We scored the hypervolume of the noise-free points each campaign found, in MAE and $\\log_{{10}}$ runtime, as a share of that of the best front known (from the surrogate at the {mi['deposited_sets_feasible']:,} feasible deposited sets and every point evaluated in the test), "
        f"with the reference point fixed at {ref['mae_eV']:.2f}~eV and {10 ** ref['log10_runtime_s']:.0f}~s, the worst values of the deposited sets' front plus 10\\% of its range. "
        f"BoFire's multi-objective strategy, with its default qLogNEHVI acquisition~\\cite{{Daulton2021_NEHVI,Ament2023_LogEI}}, reached {hv('bofire_mobo')} of the best known hypervolume (95\\% interval {hvci('bofire_mobo')}), "
        f"against {hv('random')} for random search, {hv('sobol')} for Sobol and {hv('nsga2')} for NSGA-II~\\cite{{Deb2002_NSGA2}} with a population of 10, five generations in 50 evaluations "
        f"(BoFire minus random search, paired by seed: {-smo.loc['random', 'minus_bofire_mobo']:.2f}, 95\\% interval {-smo.loc['random', 'minus_bofire_mobo_ci_hi']:.2f} to {-smo.loc['random', 'minus_bofire_mobo_ci_lo']:.2f}; Figure~\\ref{{fig:mfmo}}b).\n\n"
    )
    v["NEW_TESTS_CLOSING"] = (". The two further tests use the last two features. In them, none of the multi-fidelity methods we tested gained from the cheap runs at this budget, which leaves the fidelity parameter as an open challenge, "
                              "and Bayesian optimization mapped the trade-off between accuracy and runtime better than the evolutionary and space-filling strategies.")
    v["NEW_TESTS_FIGURE"] = (
        "\n\\begin{figure}[h]\n\\centering\n\\includegraphics[width=\\linewidth]{optimizer_crabnet_mf_mo.pdf}\n"
        "\\caption{Multi-fidelity and multi-objective tests on the CrabNet surrogates (20 campaigns per strategy, measured noise on MAE and runtime, noise-free scoring). "
        f"(a) Noise-free MAE at \\texttt{{train\\_frac}} = 1 of the set each campaign would recommend, against the A100 time it has spent, up to a budget of {mi['budget_B_gpu_hours']:.1f} GPU hours "
        "(50 full-fidelity runs of median runtime); mean over campaigns, band: standard error. "
        + ("Random search and BoFire at full fidelity run at \\texttt{train\\_frac} = 1; Hyperband, TPE with Hyperband and BoFire's multi-fidelity strategy also run at 1/9 and 1/3"
           + (f"; the {n_fail} campaigns of BoFire's multi-fidelity strategy whose model could not be fit keep their last recommendation up to the budget. " if n_fail else ". ") if with_mfbo else
           "Random search and BoFire run at \\texttt{train\\_frac} = 1; the other strategies also run at 1/9 and 1/3. ")
        + f"The dotted line marks {v['CRAB_REF_WHAT']} ({v['CRAB_REF']}~eV). "
        "(b) Noise-free MAE against runtime at \\texttt{train\\_frac} = 1 after 50 evaluations: the evaluated points (dots) and front (line) of the campaign with the median hypervolume for each strategy, "
        "and the best front known from the surrogate at the deposited sets and all evaluated points (grey). The legend gives the mean hypervolume as a share of the best front's.}\n"
        "\\label{fig:mfmo}\n\\end{figure}\n"
    )
    v["NEW_TESTS_RESPONSE"] = (
        " Two further tests use the fidelity parameter and the trade-off between accuracy and runtime (Section 4, Figure 7). "
        f"With every evaluation charged its predicted A100 runtime and a budget of {mi['budget_B_gpu_hours']:.1f} GPU hours, Hyperband and TPE with Hyperband, which also run at \\texttt{{train\\_frac}} = 1/9 and 1/3, "
        f"found no better hyperparameters than random search at full fidelity{', and BoFire' + chr(39) + 's multi-fidelity strategy found worse ones' if with_mfbo and worse else ''} (details in our answer on the fidelity parameter above). With MAE and runtime as two objectives, BoFire's multi-objective Bayesian optimization reached {hv('bofire_mobo')} of the best known hypervolume after 50 evaluations, "
        f"against {hv('random')} for random search, {hv('sobol')} for Sobol and {hv('nsga2')} for NSGA-II."
    )
    v["NEW_TESTS_MF_RESPONSE"] = (
        "\n\nWe also tested whether optimizers can exploit the fidelity parameter (Section 4, Figure 7a). Every evaluation was charged the A100 runtime the surrogate predicts for it, and each campaign could spend "
        f"{mi['budget_B_gpu_hours']:.1f} GPU hours, the cost of 50 typical full-fidelity runs (20 campaigns per strategy, measured noise, noise-free scoring of the set each campaign would recommend). "
        f"Hyperband and TPE with Hyperband (Optuna), which also run at \\texttt{{train\\_frac}} = 1/9 and 1/3 (a median {100 * r9:.0f}\\% and {100 * r3:.0f}\\% of the cost of the same set at full fidelity), "
        f"reached {mae(smf, 'hyperband')} and {mae(smf, 'tpe_hyperband')}~eV, against {mae(smf, 'random')}~eV for random search and {mae(smf, 'bofire')}~eV for Bayesian optimization at full fidelity. "
        f"Screening at low fidelity left them about {n_full('hyperband')} full-fidelity runs per campaign, against {n_full('random')} for random search, and the best sets they ran at any fidelity were no better than random search's either."
        + (f" BoFire's multi-fidelity strategy ran {100 * share9:.0f}\\% of its proposals at \\texttt{{train\\_frac}} = 1/9, so its recommendation rested on about {n_full('bofire_mf')} full-fidelity runs per campaign, "
           f"and it did {'worse than' if worse else 'no better than'} random search ({mae(smf, 'bofire_mf')}~eV)." + mfbo_fail_response if with_mfbo else "")
        + why_response
        + " The fidelity parameter is therefore defined, characterized (Figure 3) and tested with multi-fidelity optimizers (Figure 7a). At this budget, none of the methods we tested gained from the cheap runs; "
        "Section 4 reports this plainly and presents it as an open challenge that the benchmark poses for multi-fidelity methods."
    )
    v["NEW_TESTS_MD"] = (
        "\n\n**Multi-fidelity and multi-objective tests (v2 surrogates, 20 campaigns per strategy).** "
        f"Multi-fidelity, budget {mi['budget_B_gpu_hours']:.1f} A100 GPU hours per campaign (50 x the median full-fidelity runtime of random sets, {mi['median_runtime_s_train_frac_1']:.0f} s): noise-free MAE at train_frac = 1 of the recommended set "
        f"{mae(smf, 'random')} eV for random search and {mae(smf, 'bofire')} eV for BoFire at train_frac = 1, {mae(smf, 'hyperband')} eV for Hyperband and {mae(smf, 'tpe_hyperband')} eV for TPE with Hyperband"
        + (f", {mae(smf, 'bofire_mf')} eV for BoFire's multi-fidelity strategy" if with_mfbo else "")
        + f"; a run at train_frac = 1/9 or 1/3 costs a median {100 * r9:.0f}% or {100 * r3:.0f}% of the same set at 1. "
        + (f"{n_fail} of the 20 campaigns of BoFire's multi-fidelity strategy stopped with ModelFittingError after {100 * spent.min():.0f}% to {100 * spent.max():.0f}% of the budget and keep their last recommendation; "
           f"its {len(okb)} campaigns that spent the whole budget minus random search on the same seeds: {dd.mean():.3f} eV (95% interval {ok_lo:.3f} to {ok_hi:.3f}). " if with_mfbo and n_fail else "")
        + f"One run at train_frac = 1/9 or 1/3 ranks {fa_n:,} random feasible sets by their noise-free MAE at 1 with Spearman {rho('1/9', 'spearman_all_observed')} or {rho('1/3', 'spearman_all_observed')}, "
        f"but the best tenth of them only with {rho('1/9', 'spearman_best_tenth_observed')} or {rho('1/3', 'spearman_best_tenth_observed')} (one noisy run at 1: {rho('1', 'spearman_best_tenth_observed')}; `results/fidelity_agreement.csv`). "
        f"Multi-objective (MAE and log10 runtime, 50 evaluations): share of the best known hypervolume {hv('bofire_mobo')} for BoFire MOBO, {hv('random')} for random search, {hv('sobol')} for Sobol and {hv('nsga2')} for NSGA-II "
        f"(reference point {ref['mae_eV']:.3f} eV and {10 ** ref['log10_runtime_s']:.0f} s). Tables: `results/crabnet_mf_summary.csv`, `results/crabnet_mo_summary.csv`."
    )
    checks["no multi-fidelity method beats random search at full fidelity (intervals include 0)"] = bool(all(smf.loc[m, "minus_random_ci_lo"] <= 0 <= smf.loc[m, "minus_random_ci_hi"] for m in ["hyperband", "tpe_hyperband"]))
    checks["their best set at any fidelity is no better than random search's (intervals include 0)"] = bool(all(sfd.loc[m, "minus_random_ci_lo"] <= 0 <= sfd.loc[m, "minus_random_ci_hi"] for m in ["hyperband", "tpe_hyperband"]))
    checks["Hyperband methods ran fewer full-fidelity sets than random search"] = bool(max(cmf.loc[m, "evaluations_train_frac_1"] for m in ["hyperband", "tpe_hyperband"]) < cmf.loc["random", "evaluations_train_frac_1"])
    checks["BoFire MOBO has the highest mean hypervolume, its interval above the others' means"] = bool(smo.loc["bofire_mobo", "ci_lo"] > smo.drop("bofire_mobo")["mean"].max())
    checks["BoFire's multi-fidelity strategy did worse than random search (interval above 0)"] = bool(not with_mfbo or worse)
    checks["its campaigns that spent the whole budget did worse than random search too (interval above 0)"] = bool(not (with_mfbo and n_fail) or ok_lo > 0)
    checks["one run at train_frac = 1/9 and 1/3 ranks all sets well (rho > 0.75) but the best tenth poorly (rho < 0.5)"] = bool(all(fa.loc[tf, "spearman_all_observed"] > 0.75 and fa.loc[tf, "spearman_best_tenth_observed"] < 0.5 for tf in ("1/9", "1/3")))
    checks["one noisy run at full fidelity ranks the best tenth well (rho > 0.85)"] = bool(fa.loc["1", "spearman_best_tenth_observed"] > 0.85)
    checks["every multi-fidelity method ran fewer full-fidelity sets than random search"] = bool(max(cmf.loc[m, "evaluations_train_frac_1"] for m in ["hyperband", "tpe_hyperband"] + ["bofire_mf"] * with_mfbo) < cmf.loc["random", "evaluations_train_frac_1"])
    for k in list(checks)[-9:]:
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
    i = t.index("which is the setting multi-fidelity optimizers address.") + len("which is the setting multi-fidelity optimizers address.")
    j = t.index("\n\n\\begin{comment}", i)
    r.write_text(t[:i] + v["NEW_TESTS_MF_RESPONSE"] + t[j:])
print(json.dumps({k: x for k, x in v.items() if k != "FEATURE_TABLE"}, indent=1))
