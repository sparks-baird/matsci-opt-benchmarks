"""Fill templates/*.tex with the numbers from the collect outputs, and with a third
argument put the filled text into the manuscript and the response letter:

    python tools/fill.py results . ../..
"""
import json
import sys
from pathlib import Path

import pandas as pd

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
# text that later analyses add (SAASBO check, multi-fidelity and multi-objective tests)
here = Path(__file__).resolve().parent.parent
for k in ("SAASBO_PARAGRAPH", "SAASBO_RESPONSE", "SAASBO_MD", "NEW_TESTS_PARAGRAPH", "NEW_TESTS_RESPONSE", "NEW_TESTS_FIGURE"):
    v.setdefault(k, "")
v.setdefault("NEW_TESTS_CLOSING", ", which these single-objective campaigns at full fidelity did not use.")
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
    r.write_text(t[:i] + filled["response_reviewer2_utility.tex"] + "\n" + t[j:])
print(json.dumps({k: x for k, x in v.items() if k != "FEATURE_TABLE"}, indent=1))
