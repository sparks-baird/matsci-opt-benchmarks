#!/usr/bin/env python3
"""Check the AI history against the records, and write checks.md.

1. Coverage: every request, reply, work period, review and Edison task in the
   records has a row (Edison tasks from data/edison-tasks.jsonl, every branch).
2. Exact text: every prompt in data/prompts.jsonl equals the archived text of
   its record (after the archive-wide rules in redactions.tsv), and the text
   printed in build/ai-history.html, in the companion file and in the PDF
   equals data/prompts.jsonl. The one exception is listed in PROMPT_EXCEPTIONS
   below: a prompt that quotes outside feedback, which must equal its record
   with each quoted block replaced by the paraphrase listed for it in
   data/paraphrased-prompts.tsv and every other line unchanged.
3. Link form: every GitHub link in the session table has the form of its
   record kind and carries the record's thread number and id.
4. Live links: a random sample of 40 record links is checked on GitHub (the
   REST API returns the record with the same html_url, and the page loads).
5. Privacy: no credential, private link or personal detail beyond names and
   handles in any published file (flags are listed; known harmless ones are
   allowed by an explicit list). With --live, every other repository linked is
   checked to load without signing in.
6. Quotations: every passage quoted in text/history.html and in the guide of
   text/discussion.html is found word for word in the records, and in the very
   item it links to when it links to one.
7. Style: no em or en dashes in the hand-written text (text/, README.md,
   redactions.tsv, data/paraphrased.tsv and the labels in the build scripts).
8. Part 2 coverage: every post by a person in the record (issue and pull
   request descriptions, comments, review comments, reviews) is an entry of
   Part 2 of the companion file, or is listed there as left out with a reason
   that holds; every entry that is a prompt points to its session rows; the
   entries of a thread are in date order; and the counts in the PDF (Table 6,
   Table 7), its source and data/counts.json agree with the companion file.
9. Part 2 exact text: every entry given word for word equals its record
   (title and body for a description, the body otherwise) character for
   character, and its header gives the record's author, time and Zenodo id.
10. Paraphrases: every entry given as a paraphrase has its GitHub link, is a
   row of data/paraphrased.tsv with the record's kind, thread, date and author,
   carries that row's paraphrase (which quotes no one), and is listed in
   Table 8 of the PDF; every row of the file is such an entry.
11. Part 2 links: every entry, thread and left-out link has the form of its
   record kind with the record's thread number and id; every GitHub link in
   Section 4 of the PDF points to a record that exists; every anchor that the
   PDF or the companion file links to exists. With --live, a random sample of
   20 entry links is checked on GitHub as in 4.
12. Outside feedback quoted in a prompt: no run of 7 or more words of the
   quoted blocks that the exception of 2 replaces (taken from the archive at
   check time) is left in any file this folder publishes, the PDF's text
   included, other than the person's name and affiliation.

Usage, from the repository root:
    python3 -I jmi/ai-history/check_history.py ARCHIVE.jsonl.gz [--live]
"""

import csv
import html
import json
import os
import random
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import discussion as D  # noqa: E402
import sessions as S  # noqa: E402
from redact import scan  # noqa: E402

ALLOWED_FLAGS = [
    r"^https://support\.box\.com/",            # Box help pages (public)
    r"^127\.0\.0\.1$",                         # localhost
    r"^https://idetc\.secure-platform\.com/a", # conference submission site (public login page)
    r"^https://byu\.app\.box\.com/shared/static/&lt;hash&gt;",  # a URL template, not a link
    r"^2465 N 111$",                           # part of "40.2465 N 111.6478 W", a weather-grid point
    r"^350H EB$",                              # J. R. Hill's office (work address), in the signature
                                               # of his own e-mail reply on PR #12 (Part 2)
    r"^2\.3\.3\.5$",                           # section 2.3.3.5 of JMI's author instructions, quoted
                                               # in the submission-package audit (S879), not an address
]
# The only prompt allowed to differ from its record (check 2): S823, S. G. Baird's
# comment on PR #121 that quotes J. E. Florez-Coronel's review point by point. Its
# quoted blocks are replaced by the paraphrases in data/paraphrased-prompts.tsv.
PROMPT_EXCEPTIONS = {6772622592: "S823"}
SHINGLE = 7
GH = S.GH
FORMS = {
    "issue_comment": re.compile(rf"^{re.escape(GH)}/(issues|pull)/(\d+)#issuecomment-(\d+)$"),
    "review_comment": re.compile(rf"^{re.escape(GH)}/pull/(\d+)#discussion_r(\d+)$"),
    "review": re.compile(rf"^{re.escape(GH)}/pull/(\d+)#pullrequestreview-(\d+)$"),
    "issue": re.compile(rf"^{re.escape(GH)}/issues/(\d+)$"),
    "pull_request": re.compile(rf"^{re.escape(GH)}/pull/(\d+)$"),
    "file": re.compile(rf"^{re.escape(GH)}/(blob|tree|commit)/[0-9a-zA-Z]+(/[^\s]*)?$"),
}


def norm_nows(t):
    return re.sub(r"\s+", "", t or "")


ENTRY_RX = re.compile(r'<div class="entry (full|paraphrase)" id="D(\d+)" data-kind="([a-z_]+)" '
                      r'data-thread="(\d+)"><h3>([\s\S]*?)</h3>(?:<div class="note">([\s\S]*?)</div>)?'
                      r'(?:<pre>([\s\S]*?)</pre>|<p class="para">([\s\S]*?)</p>)</div>')
DISC_COLS = ["records", "entries", "prompts", "paraphrased", "left_empty", "left_automatic"]


def described(r):
    """The text a Part 2 entry gives word for word: title and body of an issue or
    pull request description, the body of anything else."""
    if r["kind"] in ("issue", "pull_request"):
        return f"{r.get('title') or ''}\n\n{r.get('body') or ''}"
    return r.get("body") or ""


def part2_checks(rec, prompts, main_html, comp, flat, live, report, failures, section):
    """Checks 8 to 11: Part 2 of the companion file and Section 4 of the PDF."""
    marker = '<h1 class="part" id="part2">'
    part2 = comp.split(marker, 1)[1] if marker in comp else ""
    entries = {}
    for m in ENTRY_RX.finditer(part2):
        mode, rid, kind, thread, head, note, pre, para = m.groups()
        entries[(kind, int(rid))] = {"mode": mode, "thread": int(thread), "head": head, "note": note or "",
                                     "pre": pre, "para": para}
    left = {}
    for m in re.finditer(r'<tr id="X(\d+)" data-kind="([a-z_]+)" data-reason="([a-z]+)"><td><a href="([^"]+)">',
                         part2):
        left[(m.group(2), int(m.group(1)))] = {"reason": m.group(3), "url": html.unescape(m.group(4))}
    hum = {key: r for key, r in rec.items.items() if key[0] in D.KINDS and S.is_human(r.get("user"))}

    def is_prompt(e):
        return e["note"].startswith("Prompt, session")

    # ---------------------------------------------------------- 8 coverage and counts
    section("8. Part 2: every post by a person is an entry or is listed as left out")
    n_div = part2.count('<div class="entry ')
    shown, gone = set(entries), set(left)
    missing = sorted(set(hum) - shown - gone)
    both = sorted(shown & gone)
    extra = sorted((shown | gone) - set(hum))
    n_para = sum(1 for e in entries.values() if e["mode"] == "paraphrase")
    reasons = Counter(x["reason"] for x in left.values())
    report.append(f"- Posts by people in the record (issue and pull request descriptions, comments, review comments "
                  f"and reviews): {len(hum)}; entries in Part 2: {len(shown)} ({len(shown) - n_para} word for word, "
                  f"{n_para} as a paraphrase); listed as left out: {len(gone)} ("
                  + ", ".join(f"{k}: {v}" for k, v in sorted(reasons.items())) + ")")
    report.append(f"- Entry blocks in Part 2: {n_div}, all of them read by this check: {n_div == len(entries)}")
    report.append("- Posts by people that are neither an entry nor listed as left out: "
                  + (", ".join(f"{k} {i}" for k, i in missing[:20]) if missing else "none"))
    report.append("- Posts both an entry and listed as left out: "
                  + (", ".join(f"{k} {i}" for k, i in both[:20]) if both else "none"))
    report.append("- Entries or left-out rows that are not posts by people in the record: "
                  + (", ".join(f"{k} {i}" for k, i in extra[:20]) if extra else "none"))
    if missing or both or extra or n_div != len(entries):
        failures.append("Part 2 coverage")
    bad_left = []
    for key, x in left.items():
        r = hum.get(key)
        if r is None:
            continue
        empty = not described(r).strip()
        ok = (x["reason"] == "empty" and empty) or (x["reason"] == "automatic" and not empty
                                                     and key[1] in D.AUTOMATIC)
        if not ok:
            bad_left.append(f"{key[0]} {key[1]} ({x['reason']})")
    empty_shown = [f"{k} {i}" for (k, i) in shown if (k, i) in hum and not described(hum[(k, i)]).strip()]
    report.append("- Every post left out meets its reason (empty: no text once whitespace is trimmed, an issue or "
                  "pull request counting its title; automatic: decided one by one and listed in "
                  "discussion.AUTOMATIC, and not empty): "
                  + ("yes" if not bad_left else "no: " + ", ".join(bad_left)))
    report.append("- Entries with no text: " + (", ".join(empty_shown) if empty_shown else "none"))
    if bad_left or empty_shown:
        failures.append("Part 2 left-out reasons")
    # prompts point to their session rows (data/prompts.jsonl)
    prompt_of = defaultdict(set)
    for p in prompts:
        for it in p["items"]:
            prompt_of[(it["kind"], it["id"])].add(p["row"])
    bad_mark = []
    for key, e in entries.items():
        marked = set(re.findall(r'href="#(S\d+)"', e["note"])) if is_prompt(e) else set()
        if marked != prompt_of.get(key, set()):
            bad_mark.append(f"{key[0]} {key[1]}")
    n_marked = sum(1 for e in entries.values() if is_prompt(e))
    n_prompt_posts = sum(1 for key in hum if key in prompt_of)
    report.append(f"- Entries marked as prompts: {n_marked}; posts by people that are a request of a session row "
                  f"in data/prompts.jsonl: {n_prompt_posts}; entries whose mark differs from the rows that hold "
                  "them: " + (", ".join(bad_mark[:20]) if bad_mark else "none"))
    if bad_mark or n_marked != n_prompt_posts:
        failures.append("Part 2 prompt marks")
    # date order within each thread, and each entry in its own thread
    bad_order, n_sec = [], 0
    sec_ids = []
    for m in re.finditer(r'<section id="T(\d+)" class="thread">([\s\S]*?)</section>', part2):
        n, last = int(m.group(1)), ""
        n_sec += 1
        sec_ids.append(n)
        for x in re.finditer(r'<div class="entry [a-z]+" id="D(\d+)" data-kind="([a-z_]+)" data-thread="(\d+)"'
                             r'|<div class="ai">(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) UTC', m.group(2)):
            if x.group(1):
                r = hum.get((x.group(2), int(x.group(1))))
                t = S.item_time(r).replace("T", " ").replace("Z", "") if r else ""
                if int(x.group(3)) != n or (r is not None and r["number"] != n):
                    bad_order.append(f"T{n}: D{x.group(1)} belongs to another thread")
            else:
                t = x.group(4)
            if t < last:
                bad_order.append(f"T{n} at {t}")
            last = max(last, t)
    report.append(f"- Thread sections: {n_sec}; entries and AI-post lines out of date order, or in the wrong "
                  "thread: " + (", ".join(bad_order[:20]) if bad_order else "none"))
    if bad_order:
        failures.append("Part 2 order")
    # counts: the companion file against Table 6 of the PDF, its source and data/counts.json
    got = {k: Counter() for k in D.KINDS}
    for key in hum:
        got[key[0]]["records"] += 1
    for key, e in entries.items():
        got[key[0]]["entries"] += 1
        got[key[0]]["prompts"] += is_prompt(e)
        got[key[0]]["paraphrased"] += e["mode"] == "paraphrase"
    for key, x in left.items():
        got[key[0]]["left_" + x["reason"]] += 1
    tot = Counter()
    for k in D.KINDS:
        tot.update(got[k])
    t6 = {m.group(1): [int(v) for v in re.findall(r"<td class=num>(?:<b>)?(\d+)", m.group(2))]
          for m in re.finditer(r'<tr data-kind="([a-z_]+)">([\s\S]*?)</tr>', main_html)}
    counts_json = json.load(open(os.path.join(HERE, "data", "counts.json"), encoding="utf-8"))
    cj = counts_json.get("discussion_by_kind", {})
    bad_c = []
    for k in D.KINDS + ["all"]:
        want = [(tot if k == "all" else got[k]).get(c, 0) for c in DISC_COLS]
        if t6.get(k) != want:
            bad_c.append(f"Table 6 row {k}: {t6.get(k)} in the PDF's source, {want} in the companion file")
        if k != "all" and [cj.get(k, {}).get(c, 0) for c in DISC_COLS] != want:
            bad_c.append(f"data/counts.json {k}")
        if flat is not None:
            label = "All" if k == "all" else D.KIND_PLURAL[k]
            if norm_nows(label + "".join(str(v) for v in want)) not in flat:
                bad_c.append(f"Table 6 row {k} not found in the PDF text")
    n_threads = len(sec_ids)
    if flat is not None:
        for sent in (f"{tot['entries']} entries in {n_threads} threads",
                     f"{tot['prompts']} prompts, also given in Section 3, and {tot['entries'] - tot['prompts']} "
                     "other posts"):
            if norm_nows(sent) not in flat:
                bad_c.append(f"sentence not in the PDF text: {sent}")
    report.append(f"- Counts by kind (records, entries, prompts, paraphrased, left out as empty, left out as "
                  f"automatic), all kinds: {[tot.get(c, 0) for c in DISC_COLS]}; Table 6 of the PDF, its source and "
                  "data/counts.json give the same numbers for every kind: "
                  + ("yes" if not bad_c else "no: " + "; ".join(bad_c)))
    if bad_c:
        failures.append("Part 2 counts")
    # per thread: the sections, Part 2's own list of threads, Table 7 and the PDF text
    per = defaultdict(lambda: [0, 0])
    for key, e in entries.items():
        per[e["thread"]][0] += 1
        per[e["thread"]][1] += is_prompt(e)
    per = dict(per)
    t7 = {int(a): [int(b), int(c)] for a, b, c in
          re.findall(r'<tr data-thread="(\d+)" data-entries="(\d+)" data-prompts="(\d+)">', main_html)}
    cidx = {int(a): [int(b), int(c)] for a, b, c in
            re.findall(r'<tr><td><a href="#T(\d+)">[^<]*</a>: [^<]*</td><td>(\d+) \((\d+)\)</td>', part2)}
    meta = {int(a): [int(b), int(c)] for a, b, c in
            re.findall(r'<section id="T(\d+)" class="thread"><h2>[^<]*</h2>\s*<div class="meta"><a href="[^"]+">'
                       r'the thread on GitHub</a> · (\d+) entr(?:ies|y) by people \((\d+) of them prompts', part2)}
    bad_t = [name for name, d in (("Table 7", t7), ("Part 2's list of threads", cidx), ("thread headings", meta))
             if d != per]
    n_pdf_rows = 0
    if flat is not None:
        for m in re.finditer(r'<tr data-thread="(\d+)"[^>]*>([\s\S]*?)</tr>', main_html):
            row_text = html.unescape(re.sub(r"<[^>]+>", "", m.group(2)))
            n_pdf_rows += norm_nows(row_text) in flat
        if n_pdf_rows != len(t7):
            bad_t.append(f"Table 7 rows found in the PDF text: {n_pdf_rows} of {len(t7)}")
    report.append(f"- Threads with entries: {len(per)}; the entries and prompts of each agree in the thread "
                  "headings, Part 2's list of threads, Table 7 of the PDF's source"
                  + (f" and the PDF text ({n_pdf_rows} of {len(t7)} rows found whole)" if flat is not None else "")
                  + ": " + ("yes" if not bad_t else "no: " + "; ".join(bad_t)))
    if bad_t:
        failures.append("Part 2 index")

    # ---------------------------------------------------------- 9 exact text
    section("9. Part 2: entries given word for word equal their records")
    n_full = n_eq = 0
    bad_text, bad_head, bad_edit = [], [], []
    for key, e in sorted(entries.items()):
        r = hum.get(key)
        if r is None:
            continue
        who = f"{S.PERSON[r['user']]} ({r['user']})" if r["user"] in S.PERSON else r["user"]
        when = S.item_time(r).replace("T", " ").replace("Z", " UTC")
        zen = "Zenodo: pending" if r.get("source") == "github-pending" else f"Zenodo id {r['id']}"
        head = html.unescape(e["head"])
        if not (head.startswith(f"<b>{who}</b> · {when} · ") and head.endswith(zen)):
            bad_head.append(f"{key[0]} {key[1]}")
        if ("edited after posting" in e["note"]) != (len(rec.revisions(r)) > 1):
            bad_edit.append(f"{key[0]} {key[1]}")
        if e["mode"] == "full":
            n_full += 1
            if html.unescape(e["pre"]) == described(r):
                n_eq += 1
            else:
                bad_text.append(f"{key[0]} {key[1]}")
    report.append(f"- {n_eq} of {n_full} entries given word for word equal the latest captured text of their "
                  "record (after the redactions of redactions.tsv), character for character"
                  + ("" if not bad_text else "; differing: " + ", ".join(bad_text[:20])))
    report.append(f"- Entries whose header does not give the record's author, time (UTC) and Zenodo id (or "
                  "\"pending\" for a post made after the archive version): "
                  + (", ".join(bad_head[:20]) if bad_head else "none"))
    report.append("- Entries marked as edited exactly when the archive holds edit records for them: "
                  + ("yes" if not bad_edit else "no: " + ", ".join(bad_edit[:20])))
    if bad_text or bad_head or bad_edit:
        failures.append("Part 2 exact text")

    # ---------------------------------------------------------- 10 paraphrases
    section("10. Part 2: entries given as a paraphrase")
    with open(os.path.join(HERE, "data", "paraphrased.tsv"), encoding="utf-8", newline="") as fh:
        tsv = {int(t["record_id"]): t for t in csv.DictReader(fh, delimiter="\t")}
    paras = {key: e for key, e in entries.items() if e["mode"] == "paraphrase"}
    bad_p = []
    for key, e in sorted(paras.items()):
        r, t = hum.get(key), tsv.get(key[1])
        if r is None:
            continue
        if t is None:
            bad_p.append(f"{key[1]}: not in data/paraphrased.tsv")
            continue
        if (t["kind"], t["thread"], t["date"], t["author"]) != (r["kind"], str(r["number"]), S.item_time(r)[:10],
                                                                r["user"]):
            bad_p.append(f"{key[1]}: kind, thread, date or author differ from the record")
        m = re.fullmatch(r"<b>Paraphrase</b> of a post that reports feedback from outside the team \(([\s\S]*?)\): "
                         r"([\s\S]*) The full text is on GitHub, at the link above\.", e["para"] or "")
        if not m or html.unescape(m.group(1)) != t["outside_person"] or html.unescape(m.group(2)) != t["paraphrase"]:
            bad_p.append(f"{key[1]}: the text differs from data/paraphrased.tsv")
        gh = re.search(r'<a class="gh" href="([^"]+)">GitHub</a>', e["head"])
        if not gh or html.unescape(gh.group(1)) != S.item_url(r):
            bad_p.append(f"{key[1]}: no GitHub link to the record")
        if re.search('["“”]', t["paraphrase"]):
            bad_p.append(f"{key[1]}: the paraphrase has a quotation mark")
        if f'<tr data-id="{key[1]}">' not in main_html:
            bad_p.append(f"{key[1]}: not in Table 8 of the PDF's source")
        if flat is not None and norm_nows(t["paraphrase"]) not in flat:
            bad_p.append(f"{key[1]}: the paraphrase is not in the PDF text")
    stale = sorted(i for i in tsv if i not in {k[1] for k in paras})
    report.append(f"- Entries given as a paraphrase: {len(paras)}; rows in data/paraphrased.tsv: {len(tsv)}; rows "
                  "that are not such an entry: " + (", ".join(map(str, stale)) if stale else "none"))
    report.append("- Each has its GitHub link, the record's kind, thread, date and author in data/paraphrased.tsv, "
                  "that row's paraphrase (with no quotation marks) in Part 2, and a row in Table 8 of the PDF: "
                  + ("yes" if not bad_p else "no: " + "; ".join(bad_p)))
    if bad_p or stale:
        failures.append("Part 2 paraphrases")

    # ---------------------------------------------------------- 11 links
    section("11. Part 2 and Section 4: links and anchors")

    def form_ok(kind, url, r):
        m = FORMS[kind].match(url)
        if not m:
            return False
        tk = (rec.threads.get(r["number"]) or {}).get("kind")
        if kind == "issue_comment":
            seg_ok = tk is None or m.group(1) == ("pull" if tk == "pull_request" else "issues")
            return seg_ok and m.group(2) == str(r["number"]) and m.group(3) == str(r["id"])
        if kind in ("review_comment", "review"):
            return m.group(1) == str(r["number"]) and m.group(2) == str(r["id"])
        return m.group(1) == str(r["number"])

    n_l, bad_l = 0, []
    for key, e in entries.items():
        r = hum.get(key)
        gh = re.search(r'<a class="gh" href="([^"]+)">GitHub</a>', e["head"])
        n_l += 1
        if r is None or not gh or not form_ok(key[0], html.unescape(gh.group(1)), r):
            bad_l.append(f"D{key[1]}")
    for key, x in left.items():
        n_l += 1
        if key not in hum or not form_ok(key[0], x["url"], hum[key]):
            bad_l.append(f"X{key[1]}")
    for m in re.finditer(r'<section id="T(\d+)" class="thread"><h2>[^<]*</h2>\s*<div class="meta"><a href="([^"]+)">'
                         r'the thread on GitHub</a>', part2):
        n, url = int(m.group(1)), html.unescape(m.group(2))
        tk = (rec.threads.get(n) or {}).get("kind", "issue")
        n_l += 1
        mm = FORMS["pull_request" if tk == "pull_request" else "issue"].match(url)
        if not mm or mm.group(1) != str(n):
            bad_l.append(f"T{n}")
    report.append(f"- {n_l - len(bad_l)} of {n_l} links of Part 2 (entries, thread headings, posts left out) have "
                  "the form of their record kind and carry the record's thread number and id"
                  + ("" if not bad_l else "; wrong: " + ", ".join(bad_l[:20])))
    # GitHub links in Section 4 of the PDF: each record linked exists, in the thread the link names
    sec4 = main_html.split('<h2 id="sec-discussion">', 1)[1].split("<h2 ", 1)[0] if '<h2 id="sec-discussion">' in main_html else ""
    by_id = {}
    for key, r in rec.items.items():
        by_id.setdefault((key[0], key[1]), r)
    n_g, bad_g = 0, []
    for url in re.findall(r'href="([^"]+)"', sec4):
        url = html.unescape(url)
        if not url.startswith(GH):
            continue
        n_g += 1
        ok = False
        for kind in ("issue_comment", "review_comment", "review"):
            m = FORMS[kind].match(url)
            if m:
                rid = int(m.groups()[-1])
                r = by_id.get((kind, rid))
                ok = r is not None and form_ok(kind, url, r)
                break
        else:
            m = FORMS["issue"].match(url) or FORMS["pull_request"].match(url)
            if m:
                t = rec.threads.get(int(m.group(1)))
                ok = t is not None and ("/pull/" in url) == (t["kind"] == "pull_request")
            else:
                ok = bool(FORMS["file"].match(url))
        if not ok:
            bad_g.append(url)
    report.append(f"- {n_g - len(bad_g)} of {n_g} GitHub links in Section 4 of the PDF point to a record that exists "
                  "(comment, review comment or review with its own thread; issue or pull request of the right kind) "
                  "or to a file or commit" + ("" if not bad_g else "; wrong: " + ", ".join(bad_g[:20])))
    # anchors
    ids = set(re.findall(r'\bid="([^"]+)"', comp))
    inner = re.findall(r'href="#([^"]+)"', comp)
    from_pdf = re.findall(r'href="ai-history-outputs\.html#([^"]+)"', main_html)
    bad_a = sorted({a for a in inner + from_pdf if a not in ids})
    report.append(f"- Anchors linked: {len(set(inner))} within the companion file and {len(set(from_pdf))} from the "
                  "PDF; anchors that do not exist: " + (", ".join(bad_a[:20]) if bad_a else "none"))
    if bad_l or bad_g or bad_a:
        failures.append("Part 2 links")
    if live:
        pool = sorted((S.item_url(hum[key]), key[0], key[1], hum[key]["number"]) for key, e in entries.items()
                      if key in hum and not is_prompt(e) and hum[key].get("source") != "github-pending")
        sample = random.Random(1230).sample(pool, min(20, len(pool)))
        ok, lines = 0, []
        for url, kind, rid, thread in sample:
            api = {"issue_comment": f"repos/{S.REPO}/issues/comments/{rid}",
                   "review_comment": f"repos/{S.REPO}/pulls/comments/{rid}",
                   "review": f"repos/{S.REPO}/pulls/{thread}/reviews/{rid}",
                   "issue": f"repos/{S.REPO}/issues/{thread}",
                   "pull_request": f"repos/{S.REPO}/pulls/{thread}"}[kind]
            res = subprocess.run(["gh", "api", api, "--jq", ".html_url"], capture_output=True, text=True)
            got_url = res.stdout.strip()
            try:
                req = urllib.request.Request(url.split("#")[0], headers={"User-Agent": "ai-history-check"})
                code = urllib.request.urlopen(req, timeout=30).status
            except Exception as ex:  # noqa: BLE001
                code = getattr(ex, "code", str(ex))
            good = got_url == url and code == 200
            ok += good
            lines.append(f"  - {'ok' if good else 'FAIL'}: {url} (API html_url "
                         f"{'matches' if got_url == url else repr(got_url)}, page HTTP {code})")
        report.append(f"- Live: {ok} of {len(sample)} randomly chosen links of entries that are not prompts resolve "
                      "(the GitHub API returns the record with exactly this html_url, and the page loads)")
        report.extend(lines)
        if ok != len(sample):
            failures.append("Part 2 live links")
    else:
        report.append("- Live links of entries: not checked (pass --live)")


def main():
    archive = sys.argv[1]
    live = "--live" in sys.argv
    rec = S.Records(archive, os.path.join(HERE, "data", "post-archive.jsonl"))
    prompts = [json.loads(l) for l in open(os.path.join(HERE, "data", "prompts.jsonl"), encoding="utf-8",
                                           newline="").read().split("\n") if l.strip()]
    rows = list(csv.DictReader(open(os.path.join(HERE, "data", "sessions.csv"), encoding="utf-8")))
    report, failures = [], []

    def section(title):
        report.append(f"\n## {title}\n")

    # ---------------------------------------------------------- 1 coverage
    section("1. Every session in the records has a row")
    prompt_ids = {(it["kind"], it["id"]) for p in prompts for it in p["items"]}
    output_ids = {(o["kind"], o["id"]) for p in prompts for o in p["outputs"]}
    work_ids = {w for p in prompts for w in p.get("work_events", [])}
    checks = []
    humans = [it for (k, _), it in rec.items.items()
              if k in ("issue", "issue_comment", "review_comment", "review") and S.is_human(it.get("user"))]
    cl = [it for it in humans if S.CLAUDE_RX.search(S.item_text(it))]
    co = [it for it in humans if S.COPILOT_RX.search(S.strip_code(S.item_text(it)))]
    checks.append(("requests mentioning @claude (people's comments, reviews, issues)", cl, prompt_ids))
    checks.append(("requests mentioning @copilot (outside code spans)", co, prompt_ids))
    bot = [it for (k, _), it in rec.items.items() if k == "issue_comment" and it.get("user") == "claude[bot]"]
    checks.append(("Claude Code replies (claude[bot] comments)", bot, output_ids))
    cop = [it for (k, _), it in rec.items.items()
           if k in ("issue_comment",) and it.get("user") == "Copilot"]
    cop += [it for (k, _), it in rec.items.items()
            if k == "review_comment" and it.get("user") == "Copilot" and it.get("in_reply_to")]
    checks.append(("Copilot coding-agent replies", cop, output_ids))
    rv = [it for (k, _), it in rec.items.items()
          if k == "review" and it.get("user") == "copilot-pull-request-reviewer[bot]"]
    checks.append(("Copilot code reviews", rv, output_ids))
    for label, items, ids in checks:
        miss = [it for it in items if (it["kind"], it["id"]) not in ids]
        report.append(f"- {label}: {len(items)} in the records, {len(items) - len(miss)} with a row"
                      + ("" if not miss else ", missing: " + ", ".join(S.item_url(m) for m in miss[:20])))
        if miss:
            failures.append(f"coverage: {label}")
    work = [e for e in rec.events.values() if e["event"] == "copilot_work_started"]
    miss = [e for e in work if e["id"] not in work_ids]
    report.append(f"- Copilot work periods (copilot_work_started events): {len(work)} in the records, "
                  f"{len(work) - len(miss)} with a row"
                  + ("" if not miss else ", missing: " + ", ".join(f"#{e.get('number')} {e['created_at']}"
                                                                   for e in miss[:20])))
    if miss:
        failures.append("coverage: Copilot work periods")
    tasks = [json.loads(l) for l in open(os.path.join(HERE, "data", "edison-tasks.jsonl"),
                                         encoding="utf-8")]
    tids = {t["task_id"] for t in tasks}
    local = set()
    for root, _, files in os.walk(os.path.join(ROOT, "edison-trajectories")):
        for f in files:
            if f.endswith(".json"):
                try:
                    d = json.load(open(os.path.join(root, f), encoding="utf-8"))
                except ValueError:
                    continue
                if isinstance(d, dict):
                    tid = d.get("task_id") or d.get("id")
                    if isinstance(tid, str) and re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", tid):
                        local.add(tid)
    have = {p["key"].replace("edison-", "") for p in prompts if p["key"].startswith("edison-")}
    report.append(f"- Edison tasks in the task files of every branch (data/edison-tasks.jsonl): "
                  f"{len(tids)}, {len(tids & have)} with a row; the {len(local)} tasks in this "
                  f"branch's edison-trajectories/ are all among them: {local <= tids}")
    if tids - have or not local <= tids:
        failures.append("coverage: Edison tasks")
    report.append(f"- Rows in the session table: {len(rows)}; rows in prompts.jsonl: {len(prompts)}")
    if len(rows) != len(prompts):
        failures.append("coverage: table and prompts differ in length")

    # ---------------------------------------------------------- 2 exact text
    section("2. Prompt text matches the records exactly")
    n_cmp = n_eq = n_first = n_first_eq = 0
    bad = []
    listed = D.read_para_prompts()
    para_tsv = D.read_paraphrased()
    exc_lines, exc_bad = [], []
    if set(listed) != set(PROMPT_EXCEPTIONS):
        exc_bad.append(f"data/paraphrased-prompts.tsv lists {sorted(listed)}, the check allows only "
                       f"{sorted(PROMPT_EXCEPTIONS)}")
    with open(D.PARA_PROMPTS, encoding="utf-8", newline="") as fh:
        for t in csv.DictReader(fh, delimiter="\t"):
            rid = int(t["record_id"])
            if PROMPT_EXCEPTIONS.get(rid) != t["row"]:
                exc_bad.append(f"{rid}: row {t['row']} in data/paraphrased-prompts.tsv")
            rep = t["replacement"]
            if not (rep.startswith("[Paraphrased") and rep.endswith("]")) or re.search('["“”\n]', rep):
                exc_bad.append(f"{rid} block {t['block']}: not one bracketed line starting [Paraphrased, "
                               "without quotation marks")
    exc_quoted = {}      # record id -> the quoted text the exception takes out (for check 12)
    for p in prompts:
        if not p["items"]:
            continue
        it0 = p["items"][0]
        item = rec.items.get((it0["kind"], it0["id"]))
        if item is None:
            continue
        if it0["kind"] == "pull_request":
            continue  # 'Original prompt' sections are compared below by containment
        want = S.item_text(item)
        if it0["id"] in PROMPT_EXCEPTIONS and it0["id"] in listed:
            rid, reps = it0["id"], listed[it0["id"]]
            ok = True
            if p["row"] != PROMPT_EXCEPTIONS[rid]:
                exc_bad.append(f"{rid} is the prompt of {p['row']}, not {PROMPT_EXCEPTIONS[rid]}")
                ok = False
            if rid not in para_tsv:
                exc_bad.append(f"{rid}: not a paraphrased entry of Part 2 (data/paraphrased.tsv)")
                ok = False
            blocks = D.quoted_blocks(want)
            if len(blocks) != len(reps):
                exc_bad.append(f"{p['row']}: the record has {len(blocks)} quoted blocks, "
                               f"data/paraphrased-prompts.tsv lists {len(reps)}")
                ok = False
            else:
                if p["prompt"] != D.paraphrase_quotes(want, reps):
                    exc_bad.append(f"{p['row']}: not the record with its quoted blocks replaced as listed")
                    ok = False
                # independently: the lines outside the quoted blocks are the record's, in order
                kept = [x for x in p["prompt"].split("\n") if x.rstrip("\r") not in reps]
                orig = [x for i, x in enumerate(want.split("\n"))
                        if not any(a <= i < b for a, b in blocks)]
                if kept != orig:
                    exc_bad.append(f"{p['row']}: a line outside the quoted blocks differs from the record")
                    ok = False
            if p.get("prompt_as_first_posted") is not None:
                revs = rec.revisions(item)
                if not (revs and p["prompt_as_first_posted"] == D.paraphrase_quotes(revs[0].get("text"), reps)):
                    exc_bad.append(f"{p['row']} (first version)")
                    ok = False
            exc_quoted[rid] = D.quoted_text(want)
            exc_lines.append(f"{p['row']} (record {rid}): {len(blocks)} quoted blocks of feedback from "
                             f"{para_tsv.get(rid, {}).get('outside_person', '?')}, each replaced by its listed "
                             "paraphrase; every other line equals the record character for character: "
                             + ("yes" if ok else "no"))
            continue
        n_cmp += 1
        if p["prompt"] == want:
            n_eq += 1
        else:
            bad.append(p["row"])
        if p.get("prompt_as_first_posted") is not None:
            n_first += 1
            revs = rec.revisions(item)
            if revs and p["prompt_as_first_posted"] == revs[0].get("text"):
                n_first_eq += 1
            else:
                bad.append(p["row"] + " (first version)")
    missing_exc = sorted(set(PROMPT_EXCEPTIONS) - set(exc_quoted))
    if missing_exc:
        exc_bad.append(f"listed exceptions not found among the prompts: {missing_exc}")
    # Edison queries against the task files (after the same redaction)
    from redact import apply_extra, redact
    tq = {t["task_id"]: t["query"] for t in tasks}
    n_ed = n_ed_eq = 0
    for p in prompts:
        if p["key"].startswith("edison-") and tq.get(p["key"][7:]):
            n_ed += 1
            if p["prompt"] == apply_extra(redact(tq[p["key"][7:]])):
                n_ed_eq += 1
            else:
                bad.append(p["row"] + " (Edison)")
    report.append(f"- {n_ed_eq} of {n_ed} Edison queries equal the query in the task files "
                  "(after redaction), character for character")
    report.append(f"- {n_eq} of {n_cmp} prompts equal the text of their archived (or pending) record, "
                  "character for character" + ("" if not bad else f"; differing: {', '.join(bad[:20])}"))
    report.append(f"- {n_first_eq} of {n_first} edited prompts give the first revision exactly as the "
                  "archive's edit record holds it")
    report.append(f"- Listed exceptions (PROMPT_EXCEPTIONS in this script, data/paraphrased-prompts.tsv): "
                  f"{len(exc_lines)}; no other prompt may differ from its record")
    report.extend(f"  - {x}" for x in exc_lines)
    if exc_bad:
        report.append("  - problems: " + "; ".join(exc_bad))
    if bad:
        failures.append("exact text: prompts.jsonl vs archive")
    if exc_bad:
        failures.append("exact text: the listed exception")
    # rendered copies
    # newline="" keeps "\r\n" in prompts as written; universal newlines would turn them into "\n"
    main_html = open(os.path.join(HERE, "build", "ai-history.html"), encoding="utf-8", newline="").read()
    comp = open(os.path.join(HERE, "ai-history-outputs.html"), encoding="utf-8", newline="").read()
    by_row = {p["row"]: p for p in prompts}
    mism_main, mism_comp, n_r = [], [], 0
    for m in re.finditer(r'<div class="prompt" id="p-(S\d+)">([\s\S]*?)</div></div>', main_html):
        row = m.group(1)
        p = by_row[row]
        pres = [html.unescape(x) for x in re.findall(r"<pre[^>]*>([\s\S]*?)</pre>", m.group(2))]
        if p["prompt"] and not p["key"].startswith("copilot-cli"):
            n_r += 1
            if p["prompt"] not in pres:
                mism_main.append(row)
    for m in re.finditer(r'<section id="(S\d+)">([\s\S]*?)</section>', comp):
        row = m.group(1)
        p = by_row[row]
        pres = [html.unescape(x) for x in re.findall(r"<pre[^>]*>([\s\S]*?)</pre>", m.group(2))]
        if p["prompt"] and not p["key"].startswith("copilot-cli") and p["prompt"] not in pres:
            mism_comp.append(row)
    for rid, row in PROMPT_EXCEPTIONS.items():
        mm = re.search(rf'<div class="prompt" id="p-{row}">([\s\S]*?)</div></div>', main_html)
        mc = re.search(rf'<section id="{row}">([\s\S]*?)</section>', comp)
        if not (mm and 'class="pnote para-note">Paraphrased in part:' in mm.group(1)):
            mism_main.append(f"{row} (no note that the quoted feedback is paraphrased)")
        if not (mc and "<h3>Prompt (paraphrased in part)</h3>" in mc.group(1)
                and '<p class="para">Paraphrased in part:' in mc.group(1)):
            mism_comp.append(f"{row} (no note that the quoted feedback is paraphrased)")
    report.append(f"- {n_r - len(mism_main)} of {n_r} prompts are printed character for character in "
                  "the document the PDF is made from" + ("" if not mism_main else f"; differing: {mism_main[:20]}"))
    report.append(f"- {n_r - len(mism_comp)} of {n_r} prompts are given character for character in the "
                  "companion file" + ("" if not mism_comp else f"; differing: {mism_comp[:20]}"))
    report.append(f"- In both, the listed exception ({', '.join(PROMPT_EXCEPTIONS.values())}) is given as in "
                  "data/prompts.jsonl, under a note that its quoted feedback from outside the team is paraphrased")
    if mism_main or mism_comp:
        failures.append("exact text: rendered copies")
    pdf = os.path.join(HERE, "ai-history.pdf")
    flat = None
    if os.path.exists(pdf):
        try:
            import pymupdf
            doc = pymupdf.open(pdf)
            text = "".join(page.get_text() for page in doc)
            text = re.sub(r"Supplementary Materials 2, page \d+ of \d+", "", text)
            flat = norm_nows(text)
            rnd = random.Random(20261229)
            cand = [p for p in prompts if p["prompt"] and not p["key"].startswith("copilot-cli")]
            sample = rnd.sample(cand, min(40, len(cand)))
            found = sum(1 for p in sample if norm_nows(p["prompt"]) in flat)
            missing = [p["row"] for p in sample if norm_nows(p["prompt"]) not in flat]
            report.append(f"- PDF text: {found} of {len(sample)} randomly chosen prompts are found in the PDF's "
                          "extracted text (whitespace ignored, since the PDF wraps lines)"
                          + ("" if not missing else f"; not found: {missing}"))
            report.append(f"- PDF: {doc.page_count} pages")
        except ImportError:
            report.append("- PDF text: not checked (PyMuPDF not installed)")

    # ---------------------------------------------------------- 3 link form
    section("3. GitHub links have the right form")
    n_links = n_ok = 0
    badl = []
    for r, p in zip(rows, prompts):
        url = r["github_link"]
        if not url:
            continue
        n_links += 1
        kind = p["items"][0]["kind"] if p["items"] else None
        ok = False
        if kind in FORMS:
            m = FORMS[kind].match(url)
            item = rec.items.get((kind, p["items"][0]["id"]))
            if m and item is not None:
                num = str(item["number"])
                if kind == "issue_comment":
                    ok = m.group(2) == num and m.group(3) == str(item["id"])
                elif kind in ("review_comment", "review"):
                    ok = m.group(1) == num and m.group(2) == str(item["id"])
                else:
                    ok = m.group(1) == num
        else:
            ok = bool(FORMS["file"].match(url)) or any(f.match(url) for f in FORMS.values())
        n_ok += ok
        if not ok:
            badl.append(f"{r['row']} {url}")
    for r in rows:
        u = r["next_comment_url"]
        if u:
            n_links += 1
            if any(FORMS[k].match(u) for k in ("issue_comment", "review_comment", "review")):
                n_ok += 1
            else:
                badl.append(f"{r['row']} {u}")
    report.append(f"- {n_ok} of {n_links} links in the session table (requests and follow-ups) have the form "
                  "of their record kind and carry the record's thread number and id"
                  + ("" if not badl else f"; wrong: {badl[:20]}"))
    if badl:
        failures.append("link form")
    actions_only = [r["row"] for r in rows if "actions/runs" in r["github_link"]]
    report.append(f"- Rows whose only link is an Actions run: {len(actions_only)}")

    # ---------------------------------------------------------- 4 live links
    section("4. A random sample of 40 links, checked live on GitHub")
    pool = sorted({(r["github_link"], p["items"][0]["kind"], p["items"][0]["id"], r["thread"])
                   for r, p in zip(rows, prompts) if p["items"] and r["github_link"].startswith(GH)
                   and p["items"][0]["kind"] in S.ITEM_KINDS})
    rnd = random.Random(1229)
    sample = rnd.sample(pool, min(40, len(pool)))
    auth = subprocess.run(["gh", "api", "rate_limit", "--jq", ".resources.core.remaining"],
                          capture_output=True, text=True) if live else None
    if live and auth.returncode != 0:
        # a rejected or expired token says nothing about the links; report it as such
        report.append("- not checked: the GitHub API refused the token "
                      f"({(auth.stdout + auth.stderr).strip()[:120]!r}); set GH_TOKEN and re-run with --live")
        failures.append("live links (no API access)")
    elif live:
        ok = 0
        lines = []
        for url, kind, rid, thread in sample:
            # the issue or pull request number is the one in the link itself
            m = re.search(r"/(?:issues|pull)/(\d+)", url)
            thread = int(m.group(1)) if m else thread
            api = {"issue_comment": f"repos/{S.REPO}/issues/comments/{rid}",
                   "review_comment": f"repos/{S.REPO}/pulls/comments/{rid}",
                   "review": f"repos/{S.REPO}/pulls/{thread}/reviews/{rid}",
                   "issue": f"repos/{S.REPO}/issues/{thread}",
                   "pull_request": f"repos/{S.REPO}/pulls/{thread}"}[kind]
            res = subprocess.run(["gh", "api", api, "--jq", ".html_url"], capture_output=True, text=True)
            got = res.stdout.strip()
            try:
                req = urllib.request.Request(url.split("#")[0], headers={"User-Agent": "ai-history-check"})
                code = urllib.request.urlopen(req, timeout=30).status
            except Exception as e:  # noqa: BLE001
                code = getattr(e, "code", str(e))
            good = got == url and code == 200
            ok += good
            lines.append(f"  - {'ok' if good else 'FAIL'}: {url} (API html_url {'matches' if got == url else repr(got)}, "
                         f"page HTTP {code})")
        report.append(f"- {ok} of {len(sample)} sampled links resolve: the GitHub API returns the record "
                      "with exactly this html_url, and the page loads (HTTP 200)")
        report.extend(lines)
        if ok != len(sample):
            failures.append("live links")
    else:
        report.append("- not run (pass --live)")

    # ---------------------------------------------------------- 5 privacy
    section("5. Credentials, private links and personal details")
    files = ["ai-history-outputs.html", "build/ai-history.html", "data/sessions.csv", "data/prompts.jsonl",
             "data/post-archive.jsonl", "data/commits.tsv", "data/session-commits.tsv", "data/pr-heads.tsv",
             "data/counts.json", "data/edison-tasks.jsonl", "data/discussion.jsonl", "data/paraphrased.tsv",
             "README.md"]
    flags = {}
    for f in files:
        path = os.path.join(HERE, f)
        if not os.path.exists(path):
            continue
        for label, s in scan(open(path, encoding="utf-8").read()):
            if label == "other-repo link":
                continue
            if any(re.search(a, s) for a in ALLOWED_FLAGS):
                continue
            flags.setdefault((label, s[:100]), set()).add(f)
    other = set()
    for f in files:
        path = os.path.join(HERE, f)
        if os.path.exists(path):
            for label, s in scan(open(path, encoding="utf-8").read()):
                if label == "other-repo link":
                    name = "/".join(s.split("/")[3:5])
                    if "..." not in name and "…" not in name:  # an excerpt cut short, not a link
                        other.add(name)
    report.append(f"- Flags left after the allowed list: {len(flags)}"
                  + "".join(f"\n  - {lab}: {s} ({', '.join(sorted(fs))})" for (lab, s), fs in flags.items()))
    report.append(f"- Other GitHub repositories linked: {len(other)} ({', '.join(sorted(other))})")
    if live:
        bad_repo = []
        for r in sorted(other):
            # organisation pages, attachments and the unsubscribe links of notification
            # e-mails (whose token is redacted) are not repositories
            if r.startswith(("orgs/", "user-attachments/", "notifications/")) or r.count("/") != 1:
                continue
            req = urllib.request.Request(f"https://github.com/{r}", method="HEAD",
                                         headers={"User-Agent": "ai-history-check"})
            try:
                code = urllib.request.urlopen(req, timeout=30).status
            except urllib.error.HTTPError as e:
                code = e.code
            except OSError as e:
                code = str(e)
            if code != 200:
                bad_repo.append(f"{r} ({code})")
        report.append("  - checked live: every one loads without signing in (HTTP 200, after any "
                      "redirect)" if not bad_repo else "  - checked live; not public: " + ", ".join(bad_repo))
        if bad_repo:
            failures.append("privacy: links to repositories that are not public")
    else:
        report.append("  - not checked live (pass --live)")
    report.append(f"- Records changed by the extra redactions in redactions.tsv: {len(set(rec.redacted))}")
    if flags:
        failures.append("privacy flags")

    # ---------------------------------------------------------- 6 quotations
    section("6. Quotations in the history text and the discussion guide are exact")
    by_url = {S.item_url(it): (S.item_text(it) or "") for it in rec.items.values()}
    # a description is quoted with its title in Part 2, so its title counts as its text too
    for it in rec.items.values():
        if it["kind"] == "pull_request":
            by_url[S.item_url(it)] = f"{it.get('title') or ''}\n\n{it.get('body') or ''}"
    pool = list(by_url.values()) + [t.get("query") or "" for t in tasks] + [t.get("answer") or "" for t in tasks]
    for name in ("history.html", "discussion.html"):
        hist = open(os.path.join(HERE, "text", name), encoding="utf-8").read()
        n_q = n_ok = n_linked = 0
        badq = []
        for m in re.finditer(r'(?:<a href="([^"]+)">)?“([^”]+)”', hist):
            url, q = m.group(1), html.unescape(m.group(2))
            url = html.unescape(url) if url else url
            n_q += 1
            if url and url in by_url:
                n_linked += 1
                if q in by_url[url]:
                    n_ok += 1
                else:
                    badq.append(q[:60] + " (not in the item it links to)")
            elif any(q in t for t in pool):
                n_ok += 1
            else:
                badq.append(q[:60])
        report.append(f"- text/{name}: {n_ok} of {n_q} quoted passages are found word for word in the records; "
                      f"{n_linked} of them link to the comment, review, issue or pull request they quote, "
                      "and each of those is found in that item" + ("" if not badq else "; not found: " + "; ".join(badq)))
        if badq:
            failures.append(f"quotations in text/{name}")

    # ---------------------------------------------------------- 6 style
    section("7. No em or en dashes in the hand-written text")
    dashed = []
    style_files = ([os.path.join("text", f) for f in sorted(os.listdir(os.path.join(HERE, "text")))]
                   + ["README.md", "redactions.tsv", os.path.join("data", "paraphrased.tsv"),
                      "discussion.py", "build_history.py"])
    for f in style_files:
        path = os.path.join(HERE, f)
        if os.path.exists(path) and re.search("[–—]", open(path, encoding="utf-8").read()):
            dashed.append(f)
    report.append(f"- Files checked: {len(style_files)} (text/, README.md, redactions.tsv, data/paraphrased.tsv, "
                  "discussion.py and build_history.py, whose labels and notes are printed)")
    report.append(f"- Files with an em or en dash: {dashed or 'none'}")
    if dashed:
        failures.append("style")

    part2_checks(rec, prompts, main_html, comp, flat, live, report, failures, section)

    # ---------------------------------------------------------- 12 outside feedback in prompts
    section("12. Outside feedback quoted in a prompt is not reproduced anywhere")

    def words(t):
        return re.findall(r"[a-z0-9]+", html.unescape(re.sub(r"<[^>]+>", " ", t or "")).lower())
    pub = {f: open(os.path.join(HERE, f), encoding="utf-8").read() for f in
           ["ai-history-outputs.html", "build/ai-history.html", "README.md", "checks.md"]
           + [os.path.join("data", x) for x in sorted(os.listdir(os.path.join(HERE, "data")))]
           + [os.path.join("text", x) for x in sorted(os.listdir(os.path.join(HERE, "text")))]
           if os.path.exists(os.path.join(HERE, f))}
    if os.path.exists(pdf):
        import pymupdf
        pub["ai-history.pdf (text)"] = "".join(pg.get_text() for pg in pymupdf.open(pdf))
    pub_sh = {f: {" ".join(w[i:i + SHINGLE]) for i in range(len(w) - SHINGLE + 1)}
              for f, w in ((f, words(t)) for f, t in pub.items())}
    left = []
    n_sh = 0
    for rid, qt in exc_quoted.items():
        w = words(qt)
        # the person's name and affiliation are given on purpose (Table 8), so runs inside them are allowed
        own = " ".join(words(para_tsv.get(rid, {}).get("outside_person", "")))
        sh = {" ".join(w[i:i + SHINGLE]) for i in range(len(w) - SHINGLE + 1)}
        sh = {x for x in sh if x not in own}
        n_sh += len(sh)
        for f, have in pub_sh.items():
            hit = sh & have
            if hit:
                left.append(f"{rid} in {f}: {len(hit)} runs")
    report.append(f"- Runs of {SHINGLE} words taken from the quoted blocks of the listed exception: {n_sh}; "
                  f"files searched: {len(pub)} (the companion file, the PDF's source and text, README.md, data/ "
                  "and text/)")
    report.append("- Runs found in a published file: " + ("none" if not left else "; ".join(left)))
    if left or not exc_quoted:
        failures.append("outside feedback quoted in a prompt")

    head = ["# Checks of the AI history (Supplementary Materials 2)", "",
            f"Run by `check_history.py` on the build of {max((r['captured'] for r in rec.pending_recs), default='')[:10]}. "
            + ("All checks passed." if not failures else "FAILED: " + "; ".join(failures))]
    open(os.path.join(HERE, "checks.md"), "w", encoding="utf-8").write("\n".join(head + report) + "\n")
    print("\n".join(head + report))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
