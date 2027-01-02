#!/usr/bin/env bash
#
# make-tracked-changes.sh -- produce a "tracked changes" (markup) PDF that
# highlights every difference between a baseline manuscript and the current
# manuscript, using latexdiff.
#
# Usage:
#   bash make-tracked-changes.sh [BASELINE.tex] [CURRENT.tex]
#
# Defaults:
#   BASELINE = revision/manuscript_v0_submitted.tex   (frozen pre-revision copy)
#   CURRENT  = manuscript.tex                          (the live, edited file)
#
# Output:
#   revision/manuscript_diff.tex and .pdf              (additions underlined,
#                                                       deletions struck through)
#
# Notes:
#   * Both inputs must use the same document class (sn-jnl here). To diff
#     against Xavier's *actual* submitted file, drop it in as the baseline
#     (see Q1 in author-questions.md) and pass it as the first argument.
#   * The diff is built inside the manuscript directory so that
#     \graphicspath{{figures/}} and \bibliography{references} resolve.
#   * Requires: latexdiff, latexmk, a TeX Live with the packages listed in
#     ../README.md (texlive-science provides algorithm.sty).
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANU_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

BASE="${1:-${SCRIPT_DIR}/manuscript_v0_submitted.tex}"
CUR="${2:-${MANU_DIR}/manuscript.tex}"
OUT_PDF="${SCRIPT_DIR}/manuscript_diff.pdf"
DIFF_TEX="${MANU_DIR}/manuscript_diff.tex"

for tool in latexdiff latexmk; do
  command -v "${tool}" >/dev/null 2>&1 || {
    echo "error: '${tool}' not found; install the toolchain (see ../README.md)" >&2
    exit 1
  }
done
for f in "${BASE}" "${CUR}"; do
  [ -f "${f}" ] || { echo "error: input not found: ${f}" >&2; exit 1; }
done

echo ">> latexdiff:"
echo "     baseline = ${BASE}"
echo "     current  = ${CUR}"
latexdiff "${BASE}" "${CUR}" > "${DIFF_TEX}"

# Deleted text can cite figures or tables that exist only in the baseline;
# print their baseline numbers instead of "??".
python3 - "${BASE}" "${CUR}" "${DIFF_TEX}" <<'PY'
import re, sys
base, cur, diff = (open(f).read() for f in sys.argv[1:4])
num, count = {}, {"figure": 0, "table": 0}
for env, body in re.findall(r"\\begin\{(figure|table)\*?\}(.*?)\\end\{\1\*?\}", base, re.S):
    count[env] += 1
    for lab in re.findall(r"\\label\{([^}]*)\}", body):
        num[lab] = count[env]
have = set(re.findall(r"\\label\{([^}]*)\}", cur))
for lab, n in num.items():
    if lab not in have:
        diff = diff.replace("\\ref{%s}" % lab, str(n))
# Table 2 is new; with wavy underlines it runs past the page, so in the markup it is set
# one size smaller and marked by color alone (\leavevmode keeps the cells aligned).
i = diff.index("\\label{tab:dictionary}")
j = diff.index("\\end{table}", i)
tab = diff[i:j].replace("\\footnotesize", "\\scriptsize", 1).replace("\\DIFaddFL{", "\\DIFaddtabFL{")
diff = diff[:i] + tab + diff[j:]
diff = diff.replace("\\begin{document}", "\\providecommand{\\DIFaddtabFL}[1]{\\leavevmode{\\protect\\color{blue}#1}}\n\\begin{document}", 1)
# the header names the two inputs by file name only, not by the folder they were built in
diff = re.sub(r"^(%DIF (?:DEL|ADD) )\S*/", r"\1", diff, flags=re.M)
# latexdiff marks up the arguments of \cmidrule in new tables (Table 4), which breaks them
diff = re.sub(r"\\cmidrule\\DIFaddFL\{(\([a-z]*\))\}\{\\DIFaddFL\{([0-9-]+)\}\}", r"\\cmidrule\1{\2}", diff)
# a deleted \section still resets the subsection counter, so the subsections after it would
# restart at 1; keep their numbers (and the references to them) as in the manuscript
diff = re.sub(r"\\section\{\\DIFdel\{[^}]*\}\}\n%DIFAUXCMD\n\\addtocounter\{section\}\{-1\}%DIFAUXCMD",
              lambda m: "\\edef\\DIFsub{\\the\\value{subsection}}" + m.group(0) + "\n\\setcounter{subsection}{\\DIFsub}%DIFAUXCMD", diff)
open(sys.argv[3], "w").write(diff)
PY

echo ">> building markup PDF ..."
( cd "${MANU_DIR}" && latexmk -pdf -interaction=nonstopmode -halt-on-error \
    manuscript_diff.tex >/dev/null )

mv -f "${MANU_DIR}/manuscript_diff.pdf" "${OUT_PDF}"

# Tidy intermediates and keep the diff source next to its PDF.
( cd "${MANU_DIR}" && latexmk -c manuscript_diff.tex >/dev/null 2>&1 || true )
mv -f "${DIFF_TEX}" "${SCRIPT_DIR}/manuscript_diff.tex"

echo ">> wrote ${OUT_PDF} and ${SCRIPT_DIR}/manuscript_diff.tex"
