#!/usr/bin/env bash
#
# make-upload-folder.sh -- collect what the journal needs into one flat folder,
# revision/upload/: the manuscript and tracked-changes sources, the response letter, the
# bibliography, the Springer Nature class and style files, every figure the three
# documents include (the article's figures as Fig1, Fig2, ..., as the journal asks), and the
# supplementary PDF (ESM_1.pdf, from make_esm.py). References to
# the Supplementary Information are written in as S-numbers, from ../supplementary.aux.
# Each document is then compiled in its own clean copy of the folder,
# to check that it builds from the folder alone, and the resulting PDFs (clean
# manuscript, tracked changes, response letter) and .bbl files (for systems that do not
# run BibTeX) are kept in upload/.
#
# Usage (from this folder, after make-tracked-changes.sh):
#   bash make-upload-folder.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANU_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
UP="${SCRIPT_DIR}/upload"
DOCS=(manuscript manuscript_diff response-to-reviewers)

rm -rf "${UP}"
mkdir -p "${UP}"
cp "${MANU_DIR}"/{manuscript.tex,references.bib,sn-jnl.cls,sn-mathphys-num.bst} "${UP}/"
cp "${SCRIPT_DIR}"/{manuscript_diff.tex,response-to-reviewers.tex} "${UP}/"

# figures: \includegraphics paths are relative to ../figures; commented-out lines
# (such as the submitted version's figures in the tracked-changes source) are skipped
for doc in "${DOCS[@]}"; do
  grep -v '^[[:space:]]*%' "${UP}/${doc}.tex" |
    grep -o '\\includegraphics\(\[[^]]*\]\)\?{[^}]*}' |
    sed 's/.*{\(.*\)}$/\1/' | grep -v '#'
done | sort -u | while read -r fig; do
  cp "${MANU_DIR}/figures/${fig}" "${UP}/"
done
# one flat folder: drop directory prefixes from the figure paths
sed -i -E 's#(\\includegraphics(\[[^]]*\])?\{)[^}#]*/#\1#g' "${UP}"/*.tex

# references to the Supplementary Information: write the S-numbers from supplementary.aux
# into the sources, so that each document compiles from this folder alone, without the SI
python3 - "${MANU_DIR}/supplementary.aux" "${UP}"/*.tex <<'PY'
import re, sys
aux = open(sys.argv[1]).read()
num = dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux))
for path in sys.argv[2:]:
    s = open(path).read()
    s = re.sub(r"(?m)^\\usepackage\{xr-hyper\}.*\n|^\\externaldocument\[si-\]\{[^}]*\}.*\n", "", s)
    s = re.sub(r"\\ref\{si-([^}]*)\}", lambda m: num[m.group(1)], s)
    open(path, "w").write(s)
PY

# the journal's file names for the article's figures: Fig1, Fig2, ... in the order the
# manuscript includes them, in the manuscript and the tracked-changes source
python3 - "${UP}" <<'PY'
import re, sys, pathlib
up = pathlib.Path(sys.argv[1])
pat = r"(\\includegraphics(?:\[[^]]*\])?\{)([^}]*)\}"
figs = []
for line in (up / "manuscript.tex").read_text().splitlines():
    if not line.lstrip().startswith("%"):
        figs += [m.group(2) for m in re.finditer(pat, line) if m.group(2) not in figs]
new = {f: f"Fig{i}{pathlib.Path(f).suffix}" for i, f in enumerate(figs, 1)}
for f, n in new.items():
    (up / f).rename(up / n)
for doc in ["manuscript.tex", "manuscript_diff.tex"]:
    p = up / doc
    p.write_text(re.sub(pat, lambda m: m.group(1) + new.get(m.group(2), m.group(2)) + "}", p.read_text()))
PY
cp "${MANU_DIR}/ESM_1.pdf" "${UP}/"

for doc in "${DOCS[@]}"; do
  tmp="$(mktemp -d)"
  cp "${UP}"/* "${tmp}/"
  rm -f "${tmp}"/*.bbl
  if ( cd "${tmp}" && latexmk -pdf -interaction=nonstopmode -halt-on-error \
         "${doc}.tex" >/dev/null 2>&1 ); then
    echo ">> ${doc}.tex compiles on its own"
    [ -f "${tmp}/${doc}.bbl" ] && cp "${tmp}/${doc}.bbl" "${UP}/"
    cp "${tmp}/${doc}.pdf" "${UP}/"
  else
    echo ">> ${doc}.tex FAILED; see ${tmp}/${doc}.log" >&2
    exit 1
  fi
  rm -rf "${tmp}"
done

echo ">> ${UP}: $(ls "${UP}" | wc -l) files"
