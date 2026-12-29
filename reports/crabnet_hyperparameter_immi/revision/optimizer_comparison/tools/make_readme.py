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
