#!/bin/bash
# Copy the output of `optimizer_benchmark_orc.sh collect` from ORC into the repository
# (needs `ssh orc` and Python with pandas), then refresh README.md and the drop-in text:
#   bash tools/fetch.sh && python tools/fill.py results . &&
#   python tools/make_readme.py results README.md templates/summary.md "collected <date>"
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG="$HERE/../../figures"
if [ "${1:-}" = mfmo ]; then
    # bash tools/fetch.sh mfmo: the output of collect_mfmo (multi-fidelity and
    # multi-objective tests), evaluations with their parameters
    SRC=matsci_runs/optimizer_benchmark_mfmo/collected
    for f in crabnet_mf_campaigns.csv crabnet_mf_curves.csv crabnet_mf_summary.csv crabnet_mf_mo.json crabnet_mf_mo_evaluations.csv.gz \
             crabnet_mo_best_front.csv crabnet_mo_campaigns.csv crabnet_mo_hypervolume_curves.csv crabnet_mo_summary.csv; do
        scp -q "orc:$SRC/$f" "$HERE/results/"
    done
    for ext in pdf png; do scp -q "orc:$SRC/crabnet_mf_mo.$ext" "$FIG/optimizer_crabnet_mf_mo.$ext"; done
    exit 0
fi
SRC="${1:-matsci_runs/optimizer_benchmark/collected}"
TMP="$(mktemp -d)"
for f in campaigns.csv rankings.csv references.csv separation.csv agreement.csv noise_effect.csv summary.json evaluations.csv.gz \
         optimizer_comparison.pdf optimizer_comparison.png optimizer_convergence.pdf optimizer_convergence.png \
         optimizer_crabnet_convergence.pdf optimizer_crabnet_convergence.png; do
    scp -q "orc:$SRC/$f" "$TMP/"
done
mkdir -p "$HERE/results"
cp "$TMP"/{campaigns.csv,rankings.csv,references.csv,separation.csv,agreement.csv,noise_effect.csv,summary.json} "$HERE/results/"
cp "$TMP"/optimizer_*.pdf "$TMP"/optimizer_*.png "$FIG/"
# every evaluation without the parameter values (those stay in the logs on ORC)
"${PYTHON:-python3}" - "$TMP/evaluations.csv.gz" "$HERE/results/evaluations.csv.gz" <<'PY'
import sys
import pandas as pd
ev = pd.read_csv(sys.argv[1])
ev.drop(columns=["params"]).to_csv(sys.argv[2], index=False, float_format="%.8g")
print(len(ev), "evaluations")
PY
rm -r "$TMP"
