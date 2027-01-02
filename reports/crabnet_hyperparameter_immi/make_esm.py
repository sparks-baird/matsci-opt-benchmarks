"""Build ESM_1.pdf, the one supplementary PDF that IMMI asks for.

Part 1 is the technical Supplementary Information (supplementary.tex); Part 2 is the history
of the AI prompts and posted outputs (ai-history/ai-history.pdf, built from HTML by
ai-history/make_pdf.sh). The two sources stay separate. This script writes Part 2's sections
into Part 1's contents list (si/part2_toc.tex), compiles Part 1 until its page count is stable,
appends Part 2 with its internal links, stamps Part 2's pages with page numbers that continue
Part 1's, links Part 2's contents entries to their pages, removes the links to the main text's
PDF (which the journal does not publish under that name) and writes one set of bookmarks.

Run from this folder after make_si.py, the manuscript build and the history build:

    python make_esm.py
"""

import json
import re
import subprocess
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
PART2 = HERE / "ai-history" / "ai-history.pdf"
TOC2 = [e for e in json.loads((HERE / "ai-history" / "build" / "part2_toc.json").read_text()) if e["in_contents"]]
PART2_TITLE = "Part 2. History of the AI prompts and posted outputs behind this study"
PART1_TITLE = "Part 1. Technical supplementary information"


def tex(s):
    return re.sub(r"([&%#_$])", r"\\\1", s)


def write_toc(n1):
    lines = [f"\\newcommand{{\\parttwopage}}{{{n1 + 1}}}", "\\newcommand{\\parttwotoc}{%"]
    lines.append(f"\\addtocontents{{toc}}{{\\protect\\contentsline{{part}}{{{PART2_TITLE}}}{{{n1 + 1}}}{{}}}}%")
    for e in TOC2:
        m = re.match(r"^(\d+(?:\.\d+)*)\.?\s+(.*)$", e["title"])
        num, title = (m.group(1), m.group(2)) if m else ("", e["title"])
        level = "section" if e["level"] == 1 else "subsection"
        lines.append(
            f"\\addtocontents{{toc}}{{\\protect\\contentsline{{{level}}}"
            f"{{\\protect\\numberline{{{num}}}{tex(title)}}}{{{n1 + e['page']}}}{{}}}}%"
        )
    lines.append("}")
    (HERE / "si" / "part2_toc.tex").write_text("\n".join(lines) + "\n")


def compile_part1():
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplementary.tex"],
            cwd=HERE, check=True, stdout=subprocess.DEVNULL,
        )  # fmt: skip
    return pymupdf.open(HERE / "supplementary.pdf").page_count


n1 = pymupdf.open(HERE / "supplementary.pdf").page_count
for _ in range(5):
    write_toc(n1)
    new = compile_part1()
    if new == n1:
        break
    n1 = new
else:
    raise RuntimeError("the page count of Part 1 does not settle")

doc = pymupdf.open(HERE / "supplementary.pdf")
toc1 = doc.get_toc()
p2 = pymupdf.open(PART2)
toc2 = p2.get_toc()
doc.insert_pdf(p2, links=True, annots=True)

# page numbers on Part 2 in the place and size of Part 1's (the number on page 2), in Latin Modern
# Roman (embedded, as Part 1's Computer Modern)
LMR_FILE = subprocess.run(["kpsewhich", "lmroman10-regular.otf"], capture_output=True, text=True, check=True).stdout.strip()
LMR = pymupdf.Font(fontfile=LMR_FILE)
words = doc[1].get_text("words")
num = max((w for w in words if w[4] == "2"), key=lambda w: w[3])
below, size = doc[1].rect.height - (num[3] - 1.6), (num[3] - num[1]) * 0.93  # baseline above the bottom edge
for i in range(n1, doc.page_count):
    page = doc[i]  # portrait or landscape: centered, at the same height above the bottom edge
    x_mid, y_base = page.rect.width / 2, page.rect.height - below
    label = str(i + 1)
    width = LMR.text_length(label, fontsize=size)
    clip = pymupdf.Rect(x_mid - 40, y_base - size, x_mid + 40, y_base + 3)
    assert not page.get_text("text", clip=clip).strip(), f"page {i + 1}: footer area not empty"
    page.insert_text((x_mid - width / 2, y_base), label, fontname="lmr", fontfile=LMR_FILE, fontsize=size)

# links from the contents entries of Part 2 to their pages
toc_pages = [i for i in range(n1) if "Contents" in doc[i].get_text()][:1]
toc_pages = list(range(toc_pages[0], toc_pages[0] + 3)) if toc_pages else []
entries = [(PART2_TITLE, 1)] + [(re.sub(r"^\d+(\.\d+)*\.?\s+", "", e["title"]), e["page"]) for e in TOC2]
for title, p in entries:
    key = title[:40]
    for i in toc_pages:
        hits = doc[i].search_for(key)
        if hits:
            r = hits[0]
            rect = pymupdf.Rect(doc[i].rect.x0 + 60, r.y0, doc[i].rect.x1 - 60, r.y1)
            doc[i].insert_link({"kind": pymupdf.LINK_GOTO, "from": rect, "page": n1 + p - 1, "to": pymupdf.Point(0, 0)})
            break
    else:
        raise RuntimeError(f"contents entry not found: {title}")

# links to manuscript.pdf (xr-hyper) would break once the files are renamed by the journal
for i in range(doc.page_count):
    for link in doc[i].get_links():
        if link["kind"] in (pymupdf.LINK_GOTOR, pymupdf.LINK_LAUNCH):
            doc[i].delete_link(link)

# Part 1's bookmarks already start with its part entry (\addcontentsline in supplementary.tex)
assert toc1[0][:2] == [1, PART1_TITLE], toc1[0]
assert toc2[0][:3] == [1, PART2_TITLE, 1], toc2[0]
doc.set_toc(toc1 + [[lvl, t, p + n1] for lvl, t, p in toc2])
doc.set_metadata(
    {
        "title": "Supplementary Material for: Materials Science Optimization Benchmark Dataset for "
        "High-dimensional, Multi-objective, Multi-fidelity Optimization of CrabNet Hyperparameters",
        "author": "Sterling G. Baird, Xavier Zaitzeff, Jeet N. Parikh, Taylor D. Sparks",
        "subject": "Integrating Materials and Manufacturing Innovation, electronic supplementary material",
        "creator": "supplementary.tex (Part 1) and ai-history/ (Part 2), joined by make_esm.py",
        "producer": "PyMuPDF",
    }
)
doc.save(HERE / "ESM_1.pdf", garbage=3, deflate=True)
print(f"ESM_1.pdf: {doc.page_count} pages (Part 1: {n1}, Part 2: {p2.page_count})")
