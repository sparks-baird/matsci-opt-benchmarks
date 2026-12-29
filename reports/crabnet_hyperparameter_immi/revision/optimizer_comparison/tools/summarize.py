"""Markdown tables from the collect outputs: python tools/summarize.py results"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

d = Path(sys.argv[1])
rk = pd.read_csv(d / "rankings.csv")
sep = pd.read_csv(d / "separation.csv")
agr = pd.read_csv(d / "agreement.csv")
ne = pd.read_csv(d / "noise_effect.csv")
ref = pd.read_csv(d / "references.csv")
summ = json.loads((d / "summary.json").read_text())
camp = pd.read_csv(d / "campaigns.csv")
METHODS = ["random", "grid", "sobol", "lhs", "ga", "ax", "ax_saasbo", "bofire"]
LAB = dict(zip(METHODS, ["Random", "Grid", "Sobol", "LHS", "GA", "Ax", "Ax + SAASBO", "BoFire"]))
BEN = ["crabnet", "particle_packing", "fullerenes", "suzuki_i", "hplc", "oer_plate_3496", "branin", "levy", "styblinski_tang"]
BL = dict(zip(BEN, ["CrabNet v2", "Particle packing", "Fullerenes", "Suzuki i", "HPLC", "OER plate", "Branin", "Levy", "Styblinski-Tang"]))
OWN = {"crabnet": "rank", "particle_packing": "rank", "fullerenes": "bnn", "suzuki_i": "bnn", "hplc": "bnn", "oer_plate_3496": "bnn", "branin": "gauss", "levy": "gauss", "styblinski_tang": "gauss"}
BEN = [b for b in BEN if b in set(rk.benchmark)]


def f(x, n=2):
    return "" if pd.isna(x) else f"{x:.{n}f}".replace("-", "−")


def rank_table(noise_of):
    out = ["| Strategy | " + " | ".join(BL[b] for b in BEN) + " |", "|---|" + "---|" * len(BEN)]
    for m in METHODS:
        cells = []
        for b in BEN:
            r = rk[(rk.benchmark == b) & (rk.noise == noise_of(b)) & (rk.method == m)]
            if not len(r):
                cells.append("")
                continue
            r = r.iloc[0]
            lo, hi = int(round(r.rank_ci_lo)), int(round(r.rank_ci_hi))
            rr = f"{lo}" if lo == hi else f"{lo}-{hi}"
            cells.append(f"{f(r.gain_mean)} ({rr})")
        out.append(f"| {LAB[m]} | " + " | ".join(cells) + " |")
    return "\n".join(out)


print("## Gain (rank 95% interval), own noise\n")
print(rank_table(lambda b: OWN[b]))
print("\n## Gain (rank interval), no noise\n")
print(rank_table(lambda b: "none"))
print("\n## n campaigns per cell:", camp.groupby(["benchmark", "noise", "method"]).size().describe()[["min", "max"]].to_dict())

print("\n## Separation\n")
print("| Benchmark | noise | epsilon2 | eta2 | pairs different | best method (gain) | spread |")
print("|---|---|---|---|---|---|---|")
for b in BEN:
    for nz in [OWN[b], "none"] + (["gauss"] if b == "crabnet" else []):
        s = sep[(sep.benchmark == b) & (sep.noise == nz)]
        if not len(s):
            continue
        s = s.iloc[0]
        r = rk[(rk.benchmark == b) & (rk.noise == nz)].sort_values("gain_mean", ascending=False).iloc[0]
        eps = f(s.get("epsilon_squared", np.nan))
        print(f"| {BL[b]} | {nz} | {eps} | {f(s.eta_squared)} | {int(s.pairs_different)}/{int(s.pairs)} | {LAB[r.method]} ({f(r.gain_mean)}) | {f(s.spread_of_method_means)} |")

print("\n## Agreement\n")
print(json.dumps(summ["kendall_w"], indent=1, default=float)[:3000])
for cond in ("noisy", "none"):
    a = agr[agr.condition == cond]
    if not len(a):
        continue
    c = a[(a.benchmark_a == "crabnet") | (a.benchmark_b == "crabnet")]
    o = a[(a.benchmark_a != "crabnet") & (a.benchmark_b != "crabnet")]
    print(f"\n{cond}: mean Spearman CrabNet vs others {c.spearman.mean():.2f} (range {c.spearman.min():.2f} to {c.spearman.max():.2f}); among others {o.spearman.mean():.2f} (range {o.spearman.min():.2f} to {o.spearman.max():.2f})")
    for b in BEN:
        x = a[(a.benchmark_a == b) | (a.benchmark_b == b)]
        print(f"  {BL[b]}: mean rho with the other benchmarks {x.spearman.mean():.2f}")

print("\n## Noise effect (adaptive methods; found / picked)\n")
print("| Benchmark | comparison | GA | Ax | Ax + SAASBO | BoFire | designs (picked) | ranking rho |")
print("|---|---|---|---|---|---|---|---|")
rc = summ.get("ranking_correlation_noise_vs_baseline", {})
for b in BEN:
    for nz, base in [(OWN[b], "none")] + ([("rank", "gauss")] if b == "crabnet" else []):
        x = ne[(ne.benchmark == b) & (ne.noise == nz) & (ne.baseline == base)].set_index("method")
        cells = []
        for m in ["ga", "ax", "ax_saasbo", "bofire"]:
            if m in x.index:
                r = x.loc[m]
                star = "*" if r.ci_lo > 0 or r.ci_hi < 0 else ""
                cells.append(f"{f(r.difference)}{star} / {f(r.difference_incumbent)}")
            else:
                cells.append("")
        dz = x.loc[[m for m in ["random", "grid", "sobol", "lhs"] if m in x.index], "difference_incumbent"]
        rho = rc.get(f"{b}/{nz}_vs_{base}", {}).get("spearman", np.nan)
        print(f"| {BL[b]} | {nz} - {base} | " + " | ".join(cells) + f" | {f(dz.mean())} | {f(rho)} |")

print("\n## References\n")
print(ref.to_string())

print("\n## CrabNet in eV (rank noise unless stated), after 50 evaluations\n")
print("| Strategy | n | rank noise: mean best MAE (SD) | picked (mean) | none | gauss | median wall time (s) |")
print("|---|---|---|---|---|---|---|")
for m in METHODS:
    row = []
    for nz in ("rank", "none", "gauss"):
        c = camp[(camp.benchmark == "crabnet") & (camp.noise == nz) & (camp.method == m)]
        row.append(c)
    c = row[0]
    if not len(c):
        continue
    print(f"| {LAB[m]} | {len(c)} | {c.final_best.mean():.4f} ({c.final_best.std():.4f}) | {c.incumbent_loss.mean():.4f} | {row[1].final_best.mean():.4f} | {row[2].final_best.mean():.4f} | {c.wall_time_s.median():.0f} |")
r = ref[ref.benchmark == "crabnet"].iloc[0]
print("reference", r.reference, "study_best", r.study_best, "sobol", r.sobol_16384_best, "dataset_emulated", r.get("dataset_emulated_best"), "measured", r.get("dataset_measured_best"), "random median", r.random_median)
