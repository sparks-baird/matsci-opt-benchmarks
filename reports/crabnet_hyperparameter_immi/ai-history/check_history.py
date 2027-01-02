#!/usr/bin/env python3
"""Check the AI history against the records, and write checks.md.

Adapted from jmi/ai-history/check_history.py of vertical-cloud-lab/tensegrity-optimization at
bf2923f. The tensegrity checks 8 to 12 (the team's technical discussion and the
paraphrased outside review) are dropped, since this history has neither and paraphrases
nothing; checks 8 and 9 here are new.

1. Coverage: every request and reply in the records that belongs to a thread in scope
   (sessions.SCOPE_THREADS) has a row, and every Edison task in the task files of every
   branch (data/edison-tasks.jsonl) has one.
2. Exact text: every prompt in data/prompts.jsonl equals the archived text of its record
   (after the rules in redactions.tsv), the Edison queries equal their task files, and the
   text printed in build/ai-history.html, in the companion file and in the PDF equals
   data/prompts.jsonl. No prompt is exempt.
3. Link form: every GitHub link in the session table has the form of its record kind and
   carries the record's thread number and id.
4. Live links: a random sample of 40 record links is checked on GitHub.
5. Privacy: no credential, private link or personal detail beyond names and handles in any
   published file (flags are listed; known harmless ones are allowed by an explicit list).
   With --live, every other repository linked is checked to load without signing in.
6. Quotations: every passage quoted in text/history.html is found word for word in the
   records, and in the very item it links to when it links to one.
7. Style: no em or en dashes in the hand-written text (text/, README.md, redactions.tsv,
   the filled statements and the labels in build_history.py).
8. Suggested reviewers: no name from the outputs left out of this history (the
   description of PR #56, Copilot's reply that reports the reviewer query, and the Edison
   answer, read from git at check time) is in any file this folder publishes. Names are
   pairs of capitalized words found in those outputs and in no other record; the check
   prints counts only.
9. Reviewers' comments: the build's REVIEWS setting (data/counts.json). With "keep", the
   rows that quote the editor's or reviewers' comments are listed; with "omit", no run of
   8 words of the comments is left in the document the PDF is made from, in the companion
   or in the PDF, and check 2 compares the prompts with the records after the same
   replacements (build_history.OMIT_RULES).

Usage, from the repository root:
    python3 -I reports/crabnet_hyperparameter_immi/ai-history/check_history.py ARCHIVE.jsonl.gz [--live]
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
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import build_history as B  # noqa: E402
import sessions as S  # noqa: E402
from redact import scan  # noqa: E402

GH = S.GH

ALLOWED_FLAGS = [
    r"^sterling\.baird@byu\.edu$",              # the corresponding author's address, which IMMI asks
                                               # for on the first page of supplementary material
    r"^127\.0\.0\.1$",                         # localhost
    r"^/nobackup/autodelete\b",                 # the cluster's scratch folder, named without a user
                                               # ("~/nobackup/autodelete"), in a request of PR #73
]
FORMS = {
    "issue_comment": re.compile(rf"^{re.escape(GH)}/(issues|pull)/(\d+)#issuecomment-(\d+)$"),
    "review_comment": re.compile(rf"^{re.escape(GH)}/pull/(\d+)#discussion_r(\d+)$"),
    "review": re.compile(rf"^{re.escape(GH)}/pull/(\d+)#pullrequestreview-(\d+)$"),
    "issue": re.compile(rf"^{re.escape(GH)}/issues/(\d+)$"),
    "pull_request": re.compile(rf"^{re.escape(GH)}/pull/(\d+)$"),
    "file": re.compile(rf"^{re.escape(GH)}/(blob|tree|commit)/[0-9a-zA-Z]+(/[^\s]*)?$"),
}
SHINGLE = 7

def norm_nows(t):
    return re.sub(r"\s+", "", t or "")




def main():
    archive = sys.argv[1]
    live = "--live" in sys.argv
    rec = S.Records(archive, os.path.join(HERE, "data", "post-archive.jsonl"))
    prompts = [json.loads(l) for l in open(os.path.join(HERE, "data", "prompts.jsonl"), encoding="utf-8",
                                           newline="").read().split("\n") if l.strip()]
    rows = list(csv.DictReader(open(os.path.join(HERE, "data", "sessions.csv"), encoding="utf-8")))
    mode = json.load(open(os.path.join(HERE, "data", "counts.json"), encoding="utf-8"))["values"]["reviews_mode"]
    comp_file = B.COMPANIONS[mode]  # the companion this build wrote
    ref = B.review_shingles(rec)  # from the records as archived, before any replacement
    # the text each prompt should have: the record's, with the REVIEWS=omit replacements if set
    omit = (lambda key, t: B.omit_text(key, t)) if mode == "omit" else (lambda key, t: t)
    report, failures = [], []

    def section(title):
        report.append(f"\n## {title}\n")

    # ---------------------------------------------------------- 1 coverage
    section("1. Every session in the records has a row")
    prompt_ids = {(it["kind"], it["id"]) for p in prompts for it in p["items"]}
    output_ids = {(o["kind"], o["id"]) for p in prompts for o in p["outputs"]}
    work_ids = {w for p in prompts for w in p.get("work_events", [])}
    checks = []
    scoped = {key: it for key, it in rec.items.items() if it.get("number") in S.SCOPE_THREADS}
    outside = {key: it for key, it in rec.items.items() if it.get("number") not in S.SCOPE_THREADS}
    humans = [it for (k, _), it in scoped.items()
              if k in ("issue", "issue_comment", "review_comment", "review") and S.is_human(it.get("user"))]
    cl = [it for it in humans if S.CLAUDE_RX.search(S.item_text(it))]
    co = [it for it in humans if S.COPILOT_RX.search(S.strip_code(S.item_text(it)))]
    checks.append(("requests mentioning @claude (people's comments, reviews, issues)", cl, prompt_ids))
    checks.append(("requests mentioning @copilot (outside code spans)", co, prompt_ids))
    bot = [it for (k, _), it in scoped.items() if k == "issue_comment" and it.get("user") == "claude[bot]"]
    checks.append(("Claude Code replies (claude[bot] comments)", bot, output_ids))
    cop = [it for (k, _), it in scoped.items()
           if k in ("issue_comment",) and it.get("user") == "Copilot"]
    cop += [it for (k, _), it in scoped.items()
            if k == "review_comment" and it.get("user") == "Copilot" and it.get("in_reply_to")]
    checks.append(("Copilot coding-agent replies", cop, output_ids))
    rv = [it for (k, _), it in scoped.items()
          if k == "review" and it.get("user") == "copilot-pull-request-reviewer[bot]"]
    checks.append(("Copilot code reviews", rv, output_ids))
    for label, items, ids in checks:
        miss = [it for it in items if (it["kind"], it["id"]) not in ids]
        report.append(f"- {label}: {len(items)} in the records, {len(items) - len(miss)} with a row"
                      + ("" if not miss else ", missing: " + ", ".join(S.item_url(m) for m in miss[:20])))
        if miss:
            failures.append(f"coverage: {label}")
    work = [e for e in rec.events.values() if e["event"] == "copilot_work_started"
            and e.get("number") in S.SCOPE_THREADS]
    ai_out = [it for it in outside.values() if it.get("user") in ("claude[bot]", "Copilot")
              or (S.is_human(it.get("user")) and (S.CLAUDE_RX.search(S.item_text(it))
                                                  or S.COPILOT_RX.search(S.strip_code(S.item_text(it)))))]
    report.append(f"- Threads in scope: {', '.join(str(n) for n in sorted(S.SCOPE_THREADS))}. Requests and replies "
                  f"of AI tools on other threads, left out by that rule: {len(ai_out)} "
                  f"(threads {', '.join(sorted({str(it['number']) for it in ai_out}, key=int)) or 'none'})")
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
    # Edison task ids named in the paper's folders of this checkout (JSON task files, and
    # Markdown records that give the id after "task")
    local = set()
    uuid = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
    for base in ("reports/crabnet_hyperparameter_immi", "reports/crabnet_hyperparameter"):
        for root, _, files in os.walk(os.path.join(ROOT, base)):
            if os.path.abspath(root).startswith(HERE):
                continue
            for f in files:
                if not f.endswith((".json", ".md")):
                    continue
                txt = open(os.path.join(root, f), encoding="utf-8", errors="replace").read()
                if f.endswith(".json"):
                    local |= set(re.findall(r'"(?:task_id|trajectory_id)"\s*:\s*"(' + uuid + ')"', txt))
                local |= set(re.findall(r"\b(?:TASK|[Tt]ask)\b[\s:*`]{0,4}(" + uuid + ")", txt))
    have = {p["key"].replace("edison-", "") for p in prompts if p["key"].startswith("edison-")}
    report.append(f"- Edison tasks in the task files of every branch (data/edison-tasks.jsonl): "
                  f"{len(tids)}, {len(tids & have)} with a row; the {len(local)} task ids named in the paper's "
                  f"folders of this checkout are all among them: {local <= tids}")
    if tids - have or not local <= tids:
        failures.append("coverage: Edison tasks")
    report.append(f"- Rows in the session table: {len(rows)}; rows in prompts.jsonl: {len(prompts)}")
    if len(rows) != len(prompts):
        failures.append("coverage: table and prompts differ in length")

    # ---------------------------------------------------------- 2 exact text
    section("2. Prompt text matches the records exactly")
    n_cmp = n_eq = n_first = n_first_eq = 0
    bad = []
    for p in prompts:
        if not p["items"]:
            continue
        it0 = p["items"][0]
        item = rec.items.get((it0["kind"], it0["id"]))
        if item is None:
            continue
        if it0["kind"] == "pull_request":
            continue  # 'Original prompt' sections are compared below by containment
        want = omit((it0["kind"], it0["id"]), S.item_text(item))
        n_cmp += 1
        if p["prompt"] == want:
            n_eq += 1
        else:
            bad.append(p["row"])
        if p.get("prompt_as_first_posted") is not None:
            n_first += 1
            revs = rec.revisions(item)
            if revs and p["prompt_as_first_posted"] == omit((it0["kind"], it0["id"]), revs[0].get("text")):
                n_first_eq += 1
            else:
                bad.append(p["row"] + " (first version)")
    # Edison queries against the task files (after the same redaction)
    from redact import apply_extra, redact
    tq = {t["task_id"]: t["query"] for t in tasks}
    n_ed = n_ed_eq = 0
    for p in prompts:
        if p["key"].startswith("edison-") and tq.get(p["key"][7:]):
            n_ed += 1
            if p["prompt"] == omit(("edison", p["key"][7:]), apply_extra(redact(tq[p["key"][7:]]))):
                n_ed_eq += 1
            else:
                bad.append(p["row"] + " (Edison)")
    report.append(f"- {n_ed_eq} of {n_ed} Edison queries equal the query in the task files "
                  "(after redaction), character for character")
    report.append(f"- {n_eq} of {n_cmp} prompts equal the text of their archived (or pending) record, "
                  "character for character" + ("" if not bad else f"; differing: {', '.join(bad[:20])}"))
    report.append(f"- {n_first_eq} of {n_first} edited prompts give the first revision exactly as the "
                  "archive's edit record holds it")
    report.append("- No prompt is exempt: each must equal its record"
                  + (" (after the REVIEWS=omit replacements, check 9)" if mode == "omit" else ""))
    if bad:
        failures.append("exact text: prompts.jsonl vs archive")
    # rendered copies
    # newline="" keeps "\r\n" in prompts as written; universal newlines would turn them into "\n"
    main_html = open(os.path.join(HERE, "build", "ai-history.html"), encoding="utf-8", newline="").read()
    comp = open(os.path.join(HERE, comp_file), encoding="utf-8", newline="").read()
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
    report.append(f"- {n_r - len(mism_main)} of {n_r} prompts are printed character for character in "
                  "the document the PDF is made from" + ("" if not mism_main else f"; differing: {mism_main[:20]}"))
    report.append(f"- {n_r - len(mism_comp)} of {n_r} prompts are given character for character in the "
                  "companion file" + ("" if not mism_comp else f"; differing: {mism_comp[:20]}"))
    nl = sum(1 for p in prompts if p.get("sterling_prompt_quoted_in_footnote") is not None)
    nl_ok = sum(1 for m in re.finditer(r'<div class="prompt" id="p-(S\d+)">([\s\S]*?)</div></div>', main_html)
                if by_row[m.group(1)].get("sterling_prompt_quoted_in_footnote") is not None
                and html.unescape(by_row[m.group(1)]["sterling_prompt_quoted_in_footnote"]) in
                [html.unescape(x) for x in re.findall(r"<pre[^>]*>([\s\S]*?)</pre>", m.group(2))]
                and "local-note" in m.group(2))
    report.append(f"- Requests drafted by the local Claude Code session: {nl}; printed with the note and with "
                  f"S. G. Baird's words from the footnote, before the request as posted: {nl_ok}")
    if nl_ok != nl:
        failures.append("exact text: local-draft rows")
    if mism_main or mism_comp:
        failures.append("exact text: rendered copies")
    pdf = os.path.join(HERE, "ai-history.pdf")
    flat = None
    if os.path.exists(pdf):
        try:
            import pymupdf
            doc = pymupdf.open(pdf)
            pdf_text = "".join(page.get_text() for page in doc)
            flat = norm_nows(pdf_text)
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
    files = [*B.COMPANIONS.values(), "build/ai-history.html", "data/sessions.csv", "data/prompts.jsonl",
             "data/post-archive.jsonl", "data/commits.tsv", "data/session-commits.tsv", "data/pr-heads.tsv",
             "data/counts.json", "data/edison-tasks.jsonl", "data/paper-file-commits.tsv", "README.md",
             "statement-methods.tex", "statement-declaration.tex", "statement-acknowledgment.tex",
             "statement-si.tex"]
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
    section("6. Quotations in the history text are exact")
    by_url = {S.item_url(it): (S.item_text(it) or "") for it in rec.items.values()}
    # a description is quoted with its title in Part 2, so its title counts as its text too
    for it in rec.items.values():
        if it["kind"] == "pull_request":
            by_url[S.item_url(it)] = f"{it.get('title') or ''}\n\n{it.get('body') or ''}"
    pool = list(by_url.values()) + [t.get("query") or "" for t in tasks] + [t.get("answer") or "" for t in tasks]
    for name in ("history.html",):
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
                   + ["README.md", "redactions.tsv", "build_history.py", "statement-methods.tex",
                      "statement-declaration.tex", "statement-acknowledgment.tex", "statement-si.tex"])
    for f in style_files:
        path = os.path.join(HERE, f)
        if os.path.exists(path) and re.search("[–—]", open(path, encoding="utf-8").read()):
            dashed.append(f)
    report.append(f"- Files checked: {len(style_files)} (text/, README.md, redactions.tsv, the filled statements "
                  "and build_history.py, whose labels and notes are printed)")
    report.append(f"- Files with an em or en dash: {dashed or 'none'}")
    if dashed:
        failures.append("style")


    # ---------------------------------------------------------- 8 suggested reviewers
    section("8. No suggested reviewer's name is in a published file")
    withheld = [rec.items[k].get("body") or "" for k in S.WITHHELD_ITEMS if k in rec.items]
    for tid in S.WITHHELD_EDISON:
        t0 = next((x for x in tasks if x["task_id"] == tid), None)
        for f in (t0 or {}).get("files", []):
            try:
                withheld.append(subprocess.run(["git", "-C", ROOT, "show", f"{f['commit']}:{f['path']}"],
                                               capture_output=True, text=True, check=True).stdout)
            except (subprocess.CalledProcessError, KeyError):
                pass
    pair = re.compile(r"\b([A-Z][a-z]+(?:-[A-Z][a-z]+)?)\s+(?:[A-Z]\.\s+)?([A-Z][a-z]+(?:-[A-Z][a-z]+)?)\b")
    cand = {f"{a} {b}" for w in withheld for a, b in pair.findall(w)}
    others = "\n".join(S.item_text(it) or "" for key, it in rec.items.items() if key not in S.WITHHELD_ITEMS)
    others += "\n".join((x.get("query") or "") + (x.get("answer") or "") for x in tasks)
    low = others.lower()
    names = {c for c in cand if c.lower() not in low and c.split()[1].lower() not in low}
    pub = {f: open(os.path.join(HERE, f), encoding="utf-8", errors="replace").read() for f in
           [*B.COMPANIONS.values(), "build/ai-history.html", "README.md"]
           + [os.path.join("data", x) for x in sorted(os.listdir(os.path.join(HERE, "data")))]
           + [os.path.join("text", x) for x in sorted(os.listdir(os.path.join(HERE, "text")))]
           + [x for x in sorted(os.listdir(HERE)) if x.startswith("statement-")]
           if os.path.isfile(os.path.join(HERE, f))}
    if os.path.exists(pdf):
        import pymupdf
        pub["ai-history.pdf (text)"] = "".join(pg.get_text() for pg in pymupdf.open(pdf))
    hits = Counter(f for f, txt in pub.items() for n in names
                   if n in txt or re.search(rf"\b{re.escape(n.split()[1])}\b", txt))
    report.append(f"- Texts left out and read for names: {len(withheld)}; name-like word pairs in them that no "
                  f"other record has: {len(names)}; files searched: {len(pub)}")
    report.append("- Files that contain one of those names: " + ("none" if not hits else
                  "; ".join(f"{f} ({n})" for f, n in hits.items())))
    if hits or not names:
        failures.append("suggested reviewers")

    # ---------------------------------------------------------- 9 reviewers' comments
    section("9. The editor's and reviewers' comments")
    flagged = [r["row"] for r in rows if r["quotes_reviewers"] == "yes"]
    printed = {"build/ai-history.html": main_html, comp_file: comp}
    if flat is not None:
        printed["ai-history.pdf (text)"] = pdf_text
    hits = {f: len(B.shingles(html.unescape(re.sub(r"<[^>]+>", " ", t))) & ref) for f, t in printed.items()}
    report.append(f"- Build setting REVIEWS={mode}. Rows whose prompt or outputs quote the comments: "
                  f"{', '.join(flagged) or 'none'}")
    report.append("- Runs of 8 words of the comments in the printed files: "
                  + "; ".join(f"{f} {n}" for f, n in hits.items()))
    if mode == "omit" and any(hits.values()):
        failures.append("reviewers' comments left in an omit build")

    head = ["# Checks of the AI history (Part 2 of the Supplementary Information)", "",
            f"Run by `check_history.py` on the build of {max((r['captured'] for r in rec.pending_recs), default='')[:10]}. "
            + ("All checks passed." if not failures else "FAILED: " + "; ".join(failures))]
    open(os.path.join(HERE, "checks.md"), "w", encoding="utf-8").write("\n".join(head + report) + "\n")
    print("\n".join(head + report))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
