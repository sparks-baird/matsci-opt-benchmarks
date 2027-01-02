#!/usr/bin/env bash
# Print build/ai-history.html (written by build_history.py) to ai-history.pdf
# with headless Chrome, in two passes: the first finds the page of each
# section, the second prints the table of contents with those page numbers.
#
# Usage, from the repository root:
#   PYTHON=/path/to/python bash reports/crabnet_hyperparameter_immi/ai-history/make_pdf.sh
# Adapted from jmi/ai-history/make_pdf.sh of vertical-cloud-lab/tensegrity-optimization at bf2923f.
# Needs Google Chrome (or Chromium) and a Python with PyMuPDF; set PYTHON to
# choose the interpreter (default: python3).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
py="${PYTHON:-python3}"
chrome="$(command -v google-chrome || command -v chromium)"
tmp="$(mktemp -d)"
print() {
  "$chrome" --headless=new --disable-gpu --no-sandbox --no-pdf-header-footer \
    --generate-pdf-document-outline --print-to-pdf="$2" "file://$1" 2>/dev/null
}
print "$here/build/ai-history.html" "$tmp/pass1.pdf"
"$py" -I - "$here" "$tmp/pass1.pdf" <<'EOF'
import re, sys, pymupdf
here, pdf = sys.argv[1], sys.argv[2]
doc = pymupdf.open(pdf)
src = open(f"{here}/build/ai-history.html", encoding="utf-8", newline="").read()
pages = {}
outline = {re.sub(r"\s+", " ", t).strip(): p for lvl, t, p in doc.get_toc()}
for sec, title in re.findall(r'<h2 id="(sec-[a-z]+)">([^<]+)</h2>', src):
    t = re.sub(r"\s+", " ", title).strip()
    pages[sec] = outline.get(t, "")
def fill(m):
    return f'<span class="pg" data-for="{m.group(1)}">{pages.get(m.group(1), "")}</span>'
out = re.sub(r'<span class="pg" data-for="(sec-[a-z]+)"></span>', fill, src)
open(f"{here}/build/ai-history.final.html", "w", encoding="utf-8", newline="").write(out)
print("section pages:", pages, "of", doc.page_count)
EOF
print "$here/build/ai-history.final.html" "$tmp/pass2.pdf"
"$py" -I - "$tmp/pass1.pdf" "$tmp/pass2.pdf" "$here/ai-history.pdf" <<'EOF'
import sys, pymupdf
a, b, out = sys.argv[1:4]
na, nb = pymupdf.open(a).page_count, pymupdf.open(b).page_count
if na != nb:
    sys.exit(f"page count changed between passes ({na} to {nb}); re-run")
doc = pymupdf.open(b)
title = "Supplementary Material 2: History of the AI prompts and posted outputs behind this study"
# Chrome drops the space at a line break of a wrapped heading in the outline; restore the title
toc = doc.get_toc(simple=False)
for entry in toc:
    if entry[1] != title and entry[1].replace(" ", "") == title.replace(" ", ""):
        entry[1] = title
        doc.set_toc(toc)
        break
doc.set_metadata({
    "title": title,
    "author": "Sterling G. Baird, Xavier Zaitzeff, Jeet N. Parikh, and Taylor D. Sparks",
    "subject": "Supplementary Material for: Materials Science Optimization Benchmark Dataset for "
               "High-dimensional, Multi-objective, Multi-fidelity Optimization of CrabNet "
               "Hyperparameters (Integrating Materials and Manufacturing Innovation)",
    "creator": "reports/crabnet_hyperparameter_immi/ai-history/build_history.py and make_pdf.sh (headless Chrome)",
    "producer": "PyMuPDF", "creationDate": "", "modDate": "",
})
doc.save(out, garbage=3, deflate=True)
print(f"{out}: {nb} pages")
EOF
rm -rf "$tmp"
