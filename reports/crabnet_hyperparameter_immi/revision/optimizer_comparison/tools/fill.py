"""Fill templates/*.tex with the numbers from the collect outputs.

    python tools/fill.py results .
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
for name in ("manuscript_section4_optimizers.tex", "response_reviewer2_utility.tex"):
    t = Path(__file__).resolve().parent.parent.joinpath("templates", name).read_text()
    for k, x in v.items():
        t = t.replace("{{" + k + "}}", x)
    assert "{{" not in t, name
    (out / name).write_text(t)
print(json.dumps(v, indent=1))
