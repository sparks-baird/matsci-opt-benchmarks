#!/usr/bin/env bash
#
# make-upload-folder.sh -- collect what the journal needs into one flat folder,
# revision/upload/: the manuscript and tracked-changes sources, the response letter, the
# bibliography, the Springer Nature class and style files, and every figure the three
# documents include. Each document is then compiled in its own clean copy of the folder,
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
