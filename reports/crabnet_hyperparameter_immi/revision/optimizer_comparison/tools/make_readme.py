"""Rewrite the Results section of README.md from the collect outputs.

    python tools/make_readme.py results README.md templates/summary.md "collected 30 Dec 2026"
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

d, readme, summary_md, stamp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
text = readme.read_text()
tables = subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("summarize.py")), str(d)], capture_output=True, text=True).stdout
sec = {}
cur = None
for line in tables.splitlines():
    if line.startswith("## "):
        cur = line[3:].strip()
        sec[cur] = []
    elif cur:
        sec[cur].append(line)
get = lambda k: "\n".join(next(v for t, v in sec.items() if t.startswith(k))).strip()
camp = pd.read_csv(d / "campaigns.csv")
s = json.loads((d / "summary.json").read_text())
ref = pd.read_csv(d / "references.csv")
n_done = len(camp)
summary = summary_md.read_text()
if "{{" in summary:  # placeholders filled by tools/fill.py (results/text_values.json)
    for k, x in json.loads((d / "text_values.json").read_text())["values"].items():
        summary = summary.replace("{{" + k + "}}", x.replace("$-$", "\u2212").replace("~", " "))
    assert "{{" not in summary, "run tools/fill.py first"
results = [f"## Results ({stamp}: {n_done:,} of 3,040 campaigns)", "", summary.strip(), ""]
results += ["### Gain over random search after 50 evaluations, each benchmark's own noise", "",
            "Mean gain over the campaigns, with the 95% bootstrap interval of the strategy's rank (1 = best) in parentheses.", "",
            get("Gain (rank 95% interval), own"), ""]
results += ["### Without noise", "", get("Gain (rank interval), no noise"), ""]
results += ["### How sharply each benchmark separates the strategies", "",
            "epsilon2: share of the rank variance of the gain explained by the strategy (Kruskal-Wallis H / (n - 1)); eta2: the same on the raw gains, which long tails inflate; pairs: strategy pairs that differ (Mann-Whitney U, Holm-adjusted p < 0.05).", "",
            get("Separation"), ""]
results += ["### Separation among the three model-based strategies (own noise)", "",
            "Mean gain (campaigns); epsilon2 and pairs (Holm-adjusted Mann-Whitney U, p < 0.05) over Ax, Ax + SAASBO and BoFire only.", "",
            get("Separation among"), ""]
W = s["kendall_w"]
agree = [f"- Kendall's W over the nine benchmarks, own noise: {W['noisy']['kendall_w']:.2f} (95% bootstrap interval {W['noisy']['ci'][0]:.2f} to {W['noisy']['ci'][1]:.2f}); without CrabNet {W['noisy']['kendall_w_without_crabnet']:.2f}; Spearman correlation of CrabNet's ranking with the mean ranking of the other eight {W['noisy']['spearman_crabnet_vs_consensus_of_others']:.2f} ({len(W['noisy']['methods'])} strategies).",
         f"- Without noise: W = {W['none']['kendall_w']:.2f}, without CrabNet {W['none']['kendall_w_without_crabnet']:.2f}, CrabNet against the others {W['none']['spearman_crabnet_vs_consensus_of_others']:.2f}.",
         "- Pairwise Spearman correlations with intervals: `results/agreement.csv`."]
results += ["### Agreement between benchmarks", ""] + agree + [""]
results += ["### Effect of noise", "",
            "Change in mean gain when the benchmark's own noise is added (paired by seed): best point evaluated / point a user would pick (best observed). `*`: 95% bootstrap interval of the first excludes 0. Designs: mean change of the picked score for the four designs (their evaluated points do not depend on the noise). Last column: Spearman correlation of the strategies' mean gains with and without noise.", "",
            get("Noise effect"), ""]
results += ["### CrabNet v2 in eV", "", get("CrabNet in eV"), ""]
sa = pd.read_csv(d / "saasbo_check.csv")
NM = {"crabnet": "CrabNet v2", "styblinski_tang": "Styblinski-Tang", "ax": "Ax", "bofire": "BoFire", "random": "Random"}
lines = ["| Benchmark | noise | SAASBO minus | mean difference in gain (95% interval) | seeds where SAASBO is better | Wilcoxon p |", "|---|---|---|---|---|---|"]
lines += [f"| {NM[r.benchmark]} | {r.noise} | {NM[r.versus]} | {r.difference:.2f} ({r.ci_lo:.2f} to {r.ci_hi:.2f}) | {r.saasbo_better} of {r.n_pairs} | {r.wilcoxon_p:.2g} |".replace("-0", "\u22120") for r in sa.itertuples()]
results += ["### SAASBO check (paired by seed)", "",
            "SAASBO assumes that only a few inputs matter; Styblinski-Tang is a sum of 23 identical one-dimensional terms, so every input matters equally. Intervals: 10,000 bootstrap resamples of the seeds.", ""] + lines + [""]
imp = pd.read_csv(d / "importance.csv")
info = json.loads((d / "importance.json").read_text())
lines = ["| Input | first-order share | total share |", "|---|---|---|"] + [f"| {r.input} | {r.first_order:.3f} | {r.total:.3f} |" for r in imp.itertuples()]
results += ["### Inputs that carry the variance of the v2 surrogate's MAE", "",
            f"Noise-free MAE at train_frac = 1 over feasible uniform random sets. First-order share Var(E[y | x_i]) / Var(y) from 20 quantile bins (levels for categorical inputs) on {info['n_first_order']:,} sets; "
            f"total share E[(y - y_i)^2] / (2 Var(y)) on {info['n_total']:,} sets, where y_i redraws x_i given the other inputs (uniform within its bounds and the native constraints). "
            f"First-order shares sum to {info['first_order_sum']:.2f}; {info['inputs_for_50pct_by_first_order']} inputs reach 50% and {info['inputs_for_80pct_by_first_order']} reach 80%. "
            "`pos_scaler` has a first-order share but almost no total effect because the constraint emb_scaler + pos_scaler <= 1 ties it to emb_scaler. "
            "`python optimizer_benchmark.py importance OUT_DIR` (with BENCH_DIR holding the forests).", ""] + lines + [""]
if (d / "crabnet_mf_summary.csv").exists():
    mi = json.loads((d / "crabnet_mf_mo.json").read_text())
    MN = {"random": "Random", "bofire": "BoFire, train_frac = 1", "bofire_mf": "BoFire multi-fidelity", "hyperband": "Hyperband (Optuna)", "tpe_hyperband": "TPE + Hyperband (Optuna)",
          "sobol": "Sobol", "nsga2": "NSGA-II (pymoo)", "bofire_mobo": "BoFire MOBO (qLogNEHVI)"}
    sm = pd.read_csv(d / "crabnet_mf_summary.csv")
    cm = pd.read_csv(d / "crabnet_mf_campaigns.csv").groupby("method").mean(numeric_only=True)
    ci = lambda r, c: f"{getattr(r, c):.3f} ({getattr(r, c + '_ci_lo'):.3f} to {getattr(r, c + '_ci_hi'):.3f})".replace("-0", "−0") if pd.notna(getattr(r, c, None)) else ""
    rec, fnd = sm[sm.score == "recommended_mae"].set_index("method"), sm[sm.score == "best_found_mae"].set_index("method")
    lines = ["| Strategy | campaigns | MAE of the recommended set (eV) | minus random | best set at any fidelity (eV) | minus random | runs at 1 / 1/3 / 1/9 |", "|---|---|---|---|---|---|---|"]
    for m in rec.index:
        r, f = next(rec.loc[[m]].itertuples()), next(fnd.loc[[m]].itertuples())
        runs = " / ".join(f"{cm.loc[m, c]:.1f}" for c in ("evaluations_train_frac_1", "evaluations_train_frac_1_3", "evaluations_train_frac_1_9"))
        lines.append(f"| {MN[m]} | {r.n_campaigns} | {r.mean:.3f} ({r.ci_lo:.3f} to {r.ci_hi:.3f}) | {ci(r, 'minus_random')} | {f.mean:.3f} ({f.ci_lo:.3f} to {f.ci_hi:.3f}) | {ci(f, 'minus_random')} | {runs} |")
    mo = pd.read_csv(d / "crabnet_mo_summary.csv")
    lines2 = ["| Strategy | campaigns | share of the best known hypervolume (95% interval) | minus BoFire MOBO |", "|---|---|---|---|"]
    lines2 += [f"| {MN[r.method]} | {r.n_campaigns} | {r.mean:.2f} ({r.ci_lo:.2f} to {r.ci_hi:.2f}) | {ci(r, 'minus_bofire_mobo')} |" for r in mo.itertuples()]
    hvp = mi["hv_reference_point"]
    results += ["### Multi-fidelity and multi-objective tests (v2 surrogates)", "",
                "Rank noise on MAE and runtime (mae_rank and runtime_rank drawn independently for every evaluation), noise-free scoring, 20 matched seeds per strategy; intervals: 2,000 bootstrap resamples of the seeds, paired by seed for differences. "
                f"Multi-fidelity: every evaluation costs the noise-free A100 runtime of the v2 runtime surrogate at its train_frac; each campaign runs until it has spent B = {mi['budget_B_s']:,.0f} s ({mi['budget_B_gpu_hours']:.2f} GPU hours), "
                f"50 x the median runtime at train_frac = 1 of 4,000 feasible random sets ({mi['median_runtime_s_train_frac_1']:.1f} s). The recommended set is the best observation at the highest train_frac evaluated; "
                "the best set at any fidelity is the lowest noise-free MAE at train_frac = 1 among all sets a campaign evaluated, which no optimizer could pick without running it at full fidelity.", ""] + lines + [""]
    results += [f"Multi-objective: MAE and log10 runtime at train_frac = 1, both minimized, 50 evaluations. Hypervolume of the noise-free points, as a share of the best known front's ({mi['best_front_points']} points: "
                f"the surrogate at the {mi['deposited_sets_feasible']:,} feasible deposited sets and every point evaluated in the test, {mi['best_front_points_from_deposited_sets']} of them from deposited sets). "
                f"Reference point MAE {hvp['mae_eV']:.4f} eV and log10 runtime {hvp['log10_runtime_s']:.4f} ({10 ** hvp['log10_runtime_s']:.0f} s): the worst values of the deposited sets' front plus 10% of its range.", ""] + lines2 + [""]
    short = {m: n for test in mi["campaigns"].values() for m, n in test.items() if n < 20}
    if short:
        results += ["Still running at this collect, so not in the figure or the paper: " + ", ".join(f"{MN[m]} ({n} of 20 campaigns finished)" for m, n in short.items()) + ".", ""]
    fails = mi.get("failed_campaigns", {})
    if fails:
        cc = pd.read_csv(d / "crabnet_mf_campaigns.csv", index_col=0)
        spent = lambda k: f", {cc.loc[k, 'total_cost_s'] / mi['budget_B_s']:.0%} of the budget" if k in cc.index else ""
        results += ["Failed campaigns (they keep their last recommendation): " + "; ".join(f"`{k}` after {x['after_evaluations']} evaluations{spent(k)} ({x['error'][:80]})" for k, x in fails.items()), ""]
    if (d / "fidelity_agreement.csv").exists():
        fa = pd.read_csv(d / "fidelity_agreement.csv", dtype={"train_frac": str})
        fj = json.loads((d / "fidelity_agreement.json").read_text())
        lines3 = ["| train_frac | median cost relative to 1 | noise RMS (eV) | Spearman, all sets | Spearman, best tenth | share of the best tenth that is also best tenth at 1 |", "|---|---|---|---|---|---|"]
        lines3 += [f"| {r.train_frac} | {r.cost_ratio_median:.2f} | {r.noise_rms_all:.4f} | {r.spearman_all_observed:.2f} ({r.spearman_all_noise_free:.2f}) | {r.spearman_best_tenth_observed:.2f} ({r.spearman_best_tenth_noise_free:.2f}) "
                   f"| {r.best_tenth_overlap_observed:.0%} ({r.best_tenth_overlap_noise_free:.0%}) |" for r in fa.itertuples()]
        results += [f"How well one run at each fidelity of the multi-fidelity test ranks {fj['n_sets']:,} feasible uniform random sets by their noise-free MAE at train_frac = 1, over all sets and among "
                    f"the best tenth at train_frac = 1 (MAE below {fj['best_tenth_threshold_mae_eV']:.3f} eV; standard deviation of their MAE {fj['mae_sd_best_tenth_train_frac_1']:.4f} eV, against "
                    f"{fj['mae_sd_all_train_frac_1']:.3f} eV over all sets). Observed values (one rank-noise draw per set, as the optimizers saw them), with the noise-free values in parentheses. "
                    "`python optimizer_benchmark.py fidelity_agreement OUT_DIR` (with BENCH_DIR holding the forests).", ""] + lines3 + [""]
rt = ref.copy()
cols = ["benchmark", "direction", "reference", "random_median", "study_best", "sobol_16384_best", "dataset_emulated_best", "dataset_measured_best", "known_optimum"]
results += ["### Reference values (benchmark units)", "",
            "`reference` is y_ref of the gain; `random_median` is R. `dataset_measured_best` is the best measured value in the dataset (CrabNet: best mean MAE of a set run at train_frac >= 0.99), shown for scale only.", "",
            rt[[c for c in cols if c in rt]].to_markdown(index=False, floatfmt=".4g"), ""]
fails = s.get("failed_campaigns", {})
if fails:
    results += ["### Failed campaigns", "", "| Campaign | Evaluations before the failure | Error |", "|---|---|---|"]
    results += [f"| `{k}` | {v['after_evaluations']} | {v['error'][:90]} |" for k, v in fails.items()]
    results += ["", "A failed campaign keeps its evaluations and its best value is carried forward to 50 evaluations.", ""]
start = text.index("## Results") if "## Results" in text else text.index("RESULTS_PLACEHOLDER")
end = text.index("## Design")
text = text[:start] + "\n".join(results) + "\n" + text[end:]
readme.write_text(text)
print("README updated:", n_done, "campaigns")
