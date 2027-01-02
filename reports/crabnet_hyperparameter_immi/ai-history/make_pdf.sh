#!/usr/bin/env bash
# Print build/ai-history.html (written by build_history.py) to ai-history.pdf, Part 2 of
# the Supplementary Information, with headless Chrome, and write build/part2_toc.json: the
# page of each section and subsection within Part 2, for the contents list and the
# bookmarks of the combined ESM_1.pdf. Part 2 has no page numbers of its own; the combined
# file numbers its pages.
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
"$chrome" --headless=new --disable-gpu --no-sandbox --no-pdf-header-footer \
  --generate-pdf-document-outline --print-to-pdf="$tmp/part2.pdf" "file://$here/build/ai-history.html" 2>/dev/null
"$py" -I - "$here" "$tmp/part2.pdf" "$here/ai-history.pdf" <<'PY'
import html, json, re, sys, pymupdf
here, src_pdf, out = sys.argv[1:4]
src = open(f"{here}/build/ai-history.html", encoding="utf-8", newline="").read()
heads = []
for m in re.finditer(r"<h([1-4])\b[^>]*>([\s\S]*?)</h\1>", src):
    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m.group(2)))).strip()
    heads.append((int(m.group(1)), text))
doc = pymupdf.open(src_pdf)
toc = doc.get_toc(simple=False)
# Chrome drops the space at a line break of a wrapped heading in the outline; give each
# entry the heading's own text, matched in document order with spaces ignored
squash = lambda t: re.sub(r"\s+", "", t)
queue = list(heads)
pages = []
for entry in toc:
    for i, (lvl, text) in enumerate(queue):
        if squash(text) == squash(entry[1]):
            entry[1] = text
            pages.append((lvl, text, entry[2]))
            del queue[:i + 1]
            break
    else:
        sys.exit(f"outline entry {entry[1]!r} matches no heading")
if queue:
    sys.exit(f"headings missing from the outline: {queue[:3]}")
doc.set_toc(toc)
# the contents of Part 2: sections (h2) at level 1, subsections (h3) at level 2 and the
# period headings of Section 1.2 (h4) at level 3; in_contents marks the entries for the
# combined contents list (the sections and the subsections of Section 1), and all of them
# are for the bookmarks
items, section = [], ""
for lvl, text, page in pages:
    if lvl == 1:
        continue
    if lvl == 2:
        section = text
    items.append({"level": lvl - 1, "title": text, "page": page,
                  "in_contents": lvl == 2 or (lvl == 3 and section.startswith("1. "))})
json.dump(items, open(f"{here}/build/part2_toc.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
title = "Part 2. History of the AI prompts and posted outputs behind this study"
doc.set_metadata({
    "title": title,
    "author": "Sterling G. Baird, Xavier Zaitzeff, Jeet N. Parikh, and Taylor D. Sparks",
    "subject": "Part 2 of the Supplementary Information for: Materials Science Optimization Benchmark "
               "Dataset for High-dimensional, Multi-objective, Multi-fidelity Optimization of CrabNet "
               "Hyperparameters (Integrating Materials and Manufacturing Innovation)",
    "creator": "reports/crabnet_hyperparameter_immi/ai-history/build_history.py and make_pdf.sh (headless Chrome)",
    "producer": "PyMuPDF", "creationDate": "", "modDate": "",
})
doc.save(out, garbage=3, deflate=True)
print(f"{out}: {doc.page_count} pages; {len(items)} contents entries in build/part2_toc.json")
PY
rm -rf "$tmp"
