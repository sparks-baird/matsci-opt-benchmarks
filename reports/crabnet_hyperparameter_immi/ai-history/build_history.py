#!/usr/bin/env python3
"""Build Part 2 of the Supplementary Information (ESM_1.pdf): the history of the AI
prompts and posted outputs behind this study.

Adapted from jmi/ai-history/build_history.py of vertical-cloud-lab/tensegrity-optimization
at bf2923f (see README.md). The tensegrity version also prints the team's technical
discussion; this one does not, since it was not asked for here.

Reads the public records (see sessions.py) and writes, in this folder:

  build/ai-history.html       the document the PDF (Part 2) is printed from
  ai-history-outputs.html     companion file: every prompt and posted output in full
                              (ai-history-outputs-reviews-omitted.html with REVIEWS=omit)
  statement-*.tex             the AI-use statements, filled from text/statement-*.tex
  data/sessions.csv           the session table as data
  data/prompts.jsonl          the exact prompt text of every session (for the checks)
  data/counts.json            the counts quoted in the summary
  figures/*.svg               the figures

Usage, from the repository root:

  curl -sL https://zenodo.org/api/records/25361543/files/conversations-2026.jsonl.gz/content \
      -o /tmp/c.jsonl.gz
  python3 -I reports/crabnet_hyperparameter_immi/ai-history/build_history.py /tmp/c.jsonl.gz
  bash reports/crabnet_hyperparameter_immi/ai-history/make_pdf.sh

The narrative sections are hand-written in text/*.html; numbers in them are
written as {{name}} and filled from data/counts.json, so they always match the
records.

Two settings, from the environment:

  COMPANION_COMMIT  the commit whose copy of the companion file the PDF and the
                    statements link to (default: the current HEAD). The companion does not
                    depend on it, so commit the companion first, then rebuild with its commit.
  REVIEWS           "keep" (default) prints the editor's and reviewers' comments where a
                    prompt or output quotes them; "omit" replaces them with a pointer to the
                    response letter (OMIT_RULES) and writes the companion under its own name.
"""

import csv
import glob
import hashlib
import html
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import sessions as S  # noqa: E402

ARCHIVE_MD5 = "9fbadbad2a7152bf11cf0e1ba27ac5d5"
TITLE = "Part 2. History of the AI prompts and posted outputs behind this study"
SHORT = "Part 2"
REVIEWS = os.environ.get("REVIEWS", "keep")
if REVIEWS not in ("keep", "omit"):
    raise SystemExit(f"REVIEWS must be keep or omit, not {REVIEWS!r}")
# each setting has its own companion, so a PDF built with "omit" never links to the comments
COMPANIONS = {"keep": "ai-history-outputs.html", "omit": "ai-history-outputs-reviews-omitted.html"}
COMPANION = COMPANIONS[REVIEWS]
COMPANION_COMMIT = (os.environ.get("COMPANION_COMMIT") or subprocess.run(
    ["git", "-C", ROOT, "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True).stdout.strip())[:7]
COMPANION_URL = (f"https://github.com/sparks-baird/matsci-opt-benchmarks/blob/{COMPANION_COMMIT}/"
                 f"reports/crabnet_hyperparameter_immi/ai-history/{COMPANION}")
COMPANION_LINE = {}  # row -> line of its section in the companion, for links to GitHub's view
# The comment on PR #54 that brought the editor's and reviewers' comments into the
# record (2026-09-18). Rows whose prompt or output repeats a run of QUOTE_WORDS words
# of its quoted blocks are listed as quoting them (Section 5, data/counts.json).
REVIEWS_ITEM = ("issue_comment", 5733828354)
QUOTE_WORDS = 8
# REVIEWS=omit: in the rows that quote the editor's or reviewers' comments, the quoted
# comments are replaced by a note. Keyed by record, (kind, id) of a GitHub item or
# ("edison", task id); each pattern matches only the quoted comments of that record.
REVIEWS_NOTE = ("[Left out of this build: the editor's and reviewers' comments quoted here. The "
                "response letter gives them in full, each with the authors' reply.]")
REVIEWS_NOTE_SHORT = "[a reviewer's words, left out of this build; see the response letter]"
OMIT_RULES = {
    # S015: the post that brought the comments into the record, one note per quoted block
    ("issue_comment", 5733828354): (r"(?m)(?:^>[^\n]*(?:\n|\Z))+", REVIEWS_NOTE),
    # S018: the list of the reviewers' criticisms in the query of the Edison review, and in
    # its answer file, which repeats the query
    ("edison", "966ce63d-ba0d-4ed5-9f92-09f5de658596"):
        (r"(?<=KEY REVIEWER CRITICISMS\n)[\s\S]*?(?=\n\nMY PLANNED RESPONSES)", REVIEWS_NOTE),
    ("edison_answer", "966ce63d-ba0d-4ed5-9f92-09f5de658596"):
        (r"(?<=KEY REVIEWER CRITICISMS\n)[\s\S]*?(?=\n\nMY PLANNED RESPONSES)", REVIEWS_NOTE),
    # S044: a phrase of Reviewer 2 in the request for the multi-fidelity test
    ("issue_comment", 8206251490): (r'"clearly defined, demonstrated, or exploited"', REVIEWS_NOTE_SHORT),
    # S057: the same phrase, in the reply of the session that wrote this history
    ("issue_comment", 8299554583):
        (r'"fidelity dimension is not clearly defined, demonstrated or exploited"', REVIEWS_NOTE_SHORT),
}
TOOLS = ["Claude Code", "GitHub Copilot", "Edison Scientific"]
TOOL_COLOR = {"Claude Code": "#257de0", "GitHub Copilot": "#f47230",
              "Edison Scientific": "#00b894"}

esc = html.escape


# ---------------------------------------------------------------- helpers

def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_line(t):
    t = re.sub(r"<!--[\s\S]*?-->", " ", t)
    t = re.sub(r"<details>[\s\S]*?</details>", " ", t)
    t = re.sub(r"<img[^>]*>", " ", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " [image] ", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"https?://\S+", "[link]", t)
    t = re.sub(r"@(claude-orc|claude|copilot)(\+[\w.\-]+)?(:\w+)?", "", t, flags=re.I)
    t = re.sub(r"[*`#]+", "", t)
    t = re.sub(r"(?<![A-Za-z0-9])_+|_+(?![A-Za-z0-9])", "", t)
    t = re.sub(r"^\s*>\s?", "", t, flags=re.M)
    t = re.sub(r"\s+", " ", t)
    return t.strip(" ,:;.-")


def cut(t, n):
    if len(t) <= n:
        return t
    t = t[:n]
    if " " in t[n // 2:]:
        t = t.rsplit(" ", 1)[0]
    return t.rstrip(" ,;:") + "…"


def request_excerpt(s, n=115):
    if s["tool"] == "Edison Scientific":
        return cut(clean_line(s.get("edison", {}).get("summary") or s["prompt_text"]), n)
    if s.get("cli"):
        return cut(clean_line(s["cli"]["prompts"][0][1]), n) if s["cli"]["prompts"] else ""
    if s["route"].startswith("command-line interface (commits") or s["route"].startswith("Autofix"):
        return "prompts not recorded"
    if s["route"] == "code review":
        return "review requested (no prompt text)"
    if s.get("local_draft") is not None:
        return cut("[drafted by local Claude Code] " + clean_line(s["prompt_text"]), n)
    if not s["prompt_text"]:
        return "request not found in the record"
    return cut(clean_line(s["prompt_text"]), n) or "(mention only)"


def result_excerpt(s, n=115):
    if s["tool"] == "Edison Scientific":
        if not s["outputs"]:
            return "no result file"
        body = s["outputs"][0]["body"]
        m = re.search(r"^#{1,4}\s+(.+)$", body, re.M)
        return cut(clean_line(m.group(1) if m else body), n)
    if s.get("cli"):
        return f"{len(s['cli']['replies'])} replies by Copilot in the export"
    if s["status"] == "commits only":
        subj = [S_commits[c]["subject"] for c in s["commits"] if c in S_commits]
        return cut("; ".join(subj), n)
    if not s["outputs"]:
        return "no reply recorded"
    if all(o.get("withheld") for o in s["outputs"]):
        return "left out: names and assesses the suggested reviewers"
    replies = [o for o in s["outputs"] if o.get("kind") != "pull_request"
               and o.get("user") != "github-actions[bot]" and not o.get("withheld")]
    prs = [o for o in s["outputs"] if o.get("kind") == "pull_request"]
    if not replies and prs:
        return cut(f"opened PR #{prs[0]['number']}: {prs[0].get('title') or ''}", n)
    o = replies[-1] if s["tool"] == "Claude Code" else replies[0]
    body = (o.get("body") or "").strip()
    if s["route"] == "code review":
        m = re.search(r"## Pull request overview\s+([^\n]+)", body)
        return cut(clean_line(m.group(1) if m else body), n)
    if body.startswith("**Claude encountered an error"):
        return cut(clean_line(body.split("\n")[0]), n)
    lines = body.split("\n")
    if lines and lines[0].startswith("**Claude"):
        lines = lines[1:]
    while lines and (not lines[0].strip() or lines[0].strip() == "---"):
        lines = lines[1:]
    text = "\n".join(lines)
    generic = re.compile(r"(?i)^(todos?|to-?do list|tasks?|task list|progress|plan|checklist|status|"
                         r"steps|work items|summary)\W*$")
    label = re.compile(r"(?i)^(short answer|tl;?dr|answer|bottom line|results?|update|verdict)\W*$")
    tlines = text.split("\n")
    for i, ln in enumerate(tlines):
        m = re.match(r"^#{2,4}\s+(.+)$", ln)
        if not m:
            continue
        h = clean_line(m.group(1))
        if not h or generic.match(h):
            continue
        if label.match(h):
            for nxt in tlines[i + 1:]:
                if clean_line(nxt) and not nxt.startswith("#"):
                    return cut(h + ": " + clean_line(nxt), n)
            continue
        return cut(h, n)
    for ln in lines:
        st = ln.strip()
        if st.startswith(">") or not clean_line(ln) or st == "---" or re.match(r"^[-*]\s*\[[ xX]\]", st):
            continue
        return cut(clean_line(ln), n)
    return "(reply has no text)"


def end_time(s):
    times = [S.ts(s["start"])] if s["start"] else []
    for o in s["outputs"]:
        fields = ("created_at",) if o.get("kind") == "pull_request" else (
            "updated_at", "created_at", "submitted_at")
        for f in fields:
            if o.get(f) and re.match(r"\d{4}-\d\d-\d\dT", o[f]):
                times.append(S.ts(o[f]))
    if s.get("work_finished"):
        times.append(S.ts(s["work_finished"]))
    return max(times) if times else None


def thread_title(rec, n):
    t = rec.threads.get(n)
    return (t or {}).get("title") or ""


def person(handle):
    return S.PERSON.get(handle) or S.PERSON.get({"Sterling G. Baird": "sgbaird",
                                                 "Sterling Baird": "sgbaird"}.get(handle, ""), "")


def model_label(s):
    m = s["model"]
    if s["model_source"] in ("commit trailer", "run log"):
        return m
    if s["model_source"] == "selector":
        return f"{m} (selector)"
    if s["tool"] == "Edison Scientific":
        return m.replace("job-futurehouse-", "")
    return "not recorded"


def tool_label(s):
    r = s["route"]
    if s["tool"] == "Claude Code":
        if r.startswith("command-line"):
            return "Claude Code CLI (commits only)"
        return "Claude Code Action" + (" (print)" if "print" in r else " (ORC)" if "orc" in r else "")
    if s["tool"] == "GitHub Copilot":
        if r == "code review":
            return "Copilot code review"
        if r.startswith("Autofix"):
            return "Copilot Autofix"
        if r.startswith("command-line interface (session"):
            return "Copilot CLI (session export)"
        if r.startswith("command-line"):
            return "Copilot CLI (commits only)"
        return "Copilot coding agent"
    return "Edison"


def permalink(item):
    if item is None:
        return ""
    if item.get("source") == "github-pending":
        return "pending"
    return f"{S.ARCHIVE_DOI}, {S.ARCHIVE_FILE}, id {item['id']}"


# ---------------------------------------------------------------- derive

def derive(sessions, rec, commits):
    by_prompt = {}
    for s in sessions:
        for it in s["prompt_items"][:1]:
            by_prompt[(it["kind"], it["id"])] = s
    for s in sessions:
        s["date"] = s["start"][:10]
        s["month"] = s["start"][:7]
        s["tool_label"] = tool_label(s)
        s["model_label"] = model_label(s)
        s["person"] = person(s["requester"])
        s["request"] = request_excerpt(s)
        s["result"] = result_excerpt(s)
        p = s["prompt_items"][0] if s["prompt_items"] else None
        s["prompt_url"] = S.item_url(p) if p else ""
        if s["tool"] == "Edison Scientific":
            s["prompt_url"] = (s["edison"]["query_url"] or s["edison"]["answer_url"]
                               or f"{S.GH}/commit/{s['edison']['first_commit'][:7]}")
        if s.get("cli"):
            s["prompt_url"] = f"{S.GH}/blob/4647c2c/{s['cli']['file']}"
        if s["status"] == "commits only" and s["commits"]:
            s["prompt_url"] = f"{S.GH}/commit/{s['commits'][0][:7]}"
        if not p and s["outputs"] and s["outputs"][0].get("url", "").startswith(S.GH + "/"):
            s["prompt_url"] = s["prompt_url"] or s["outputs"][0]["url"]
        s["output_url"] = s["outputs"][0].get("url", "") if s["outputs"] else ""
        s["permalink"] = permalink(p) if p and p.get("kind") in S.ITEM_KINDS else (
            "pending" if s.get("pending") else "")
        if not s["permalink"]:
            if s["tool"] == "Edison Scientific" and s["edison"]["first_commit"]:
                s["permalink"] = ("repository files (no Zenodo record), commit "
                                  + s["edison"]["first_commit"][:7])
            elif s["tool"] == "Edison Scientific" or s.get("cli") or s["status"] == "commits only":
                s["permalink"] = "repository file (no Zenodo record)"
            elif s["outputs"] and s["outputs"][0].get("kind") in S.ITEM_KINDS:
                s["permalink"] = permalink(s["outputs"][0]) + " (reply)"
        # what came of it
        cs = [commits[c] for c in s["commits"] if c in commits]
        where = []
        if any(c["on_main"] == "1" for c in cs):
            where.append("main")
        if any(c["on_manuscript"] == "1" for c in cs):
            where.append("revision branch")
        s["kept_in"] = where
        came = []
        if cs:
            came.append(f"{len(cs)} commit{'s' if len(cs) != 1 else ''} "
                        + ("on its branch (" if s.get("commits_source") == "branch" else "named (")
                        + ", ".join(c["sha"][:7] for c in cs[:3]) + (", …" if len(cs) > 3 else "")
                        + ")")
            came.append("in " + ", ".join(where) if where else "not in main or the revision branch")
        text = "\n".join(o.get("body") or "" for o in s["outputs"])
        m = re.search(r"opened a new pull request, #(\d+)", text)
        if m:
            came.append(f"new PR #{m.group(1)}")
        for o in s["outputs"]:
            if o.get("kind") == "pull_request":
                came.append(f"opened PR #{o['number']}")
        if "Create PR ➔" in text:
            came.append("branch pushed; PR link offered")
        if s.get("edison"):
            came.append("answer left out here (it is in the task file)" if any(o.get("withheld") for o in s["outputs"])
                        else "answer in " + (s["edison"]["answer_file"] or "no answer file"))
            if s["edison"].get("parent_sid"):
                came.append("submitted during " + s["edison"]["parent_sid"])
            elif s["edison"].get("committed_by_sid"):
                came.append("files committed by " + s["edison"]["committed_by_sid"])
        if not came:
            came.append({"error": "run failed", "no reply recorded": "no reply",
                         "stopped without a final reply": "run stopped",
                         "in progress when fetched": "run still in progress at the cutoff",
                         "no work session or reply recorded": "no reply"}.get(
                             s["status"], "no commit named in the reply"))
        s["came_of_it"] = "; ".join(came)
        # recorded human follow-up
        end = end_time(s)
        s["followup"] = None
        if s["thread"] is not None and end is not None:
            for r in rec.by_thread.get(s["thread"], []):
                if not S.is_human(r.get("user")):
                    continue
                if p is not None and r["id"] == p["id"]:
                    continue
                if any(r["id"] == q["id"] for q in s["prompt_items"]):
                    continue
                if S.ts(S.item_time(r)) <= end:
                    continue
                nxt = by_prompt.get((r["kind"], r["id"]))
                s["followup"] = {
                    "date": S.item_time(r)[:10], "user": r["user"], "url": S.item_url(r),
                    "text": cut(clean_line(S.item_text(r)), 160),
                    "next_sid": nxt["sid"] if nxt else None,
                    "pending": r.get("source") == "github-pending",
                }
                break
        merges = [e for e in rec.events_by_thread.get(s["thread"], [])
                  if e["event"] == "merged" and s["start"] and e["created_at"] >= s["start"]]
        s["merged"] = (merges[0]["created_at"][:10], merges[0].get("actor")) if merges else None
    return sessions


S_commits = {}


# ---------------------------------------------------------------- counts

def counts(sessions, rec):
    c = {}
    c["n_sessions"] = len(sessions)
    c["by_tool"] = Counter(s["tool"] for s in sessions)
    c["by_tool_label"] = Counter(s["tool_label"] for s in sessions)
    c["by_model"] = Counter((s["tool"], s["model_label"]) for s in sessions)
    c["by_month_tool"] = defaultdict(Counter)
    for s in sessions:
        c["by_month_tool"][s["month"]][s["tool"]] += 1
    c["by_person_tool"] = defaultdict(Counter)
    for s in sessions:
        who = s["person"] or (s["requester"] or "not recorded")
        c["by_person_tool"][who][s["tool"]] += 1
    c["by_handle"] = Counter(s["requester"] or "not recorded" for s in sessions)
    c["by_status"] = Counter((s["tool_label"], s["status"]) for s in sessions)
    c["pending"] = sum(1 for s in sessions if s["permalink"] == "pending")
    out_chars = 0
    for s in sessions:
        for o in s["outputs"]:
            out_chars += len(o.get("body") or "")
    c["output_chars"] = out_chars
    c["prompt_chars"] = sum(len(s["prompt_text"] or "") for s in sessions)
    c["with_commits"] = sum(1 for s in sessions if s["commits"])
    c["kept"] = sum(1 for s in sessions if s["kept_in"])
    c["no_followup"] = sum(1 for s in sessions if not s["followup"] and s["thread"] is not None)
    c["no_thread"] = sum(1 for s in sessions if s["thread"] is None)
    return c


# ---------------------------------------------------------------- figures

def figures(sessions, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#999999",
        "axes.labelcolor": "#191919", "xtick.color": "#444444", "ytick.color": "#444444",
        "svg.fonttype": "none", "svg.hashsalt": "ai-history",
    })
    os.makedirs(outdir, exist_ok=True)
    months = sorted({s["month"] for s in sessions})
    data = {t: [sum(1 for s in sessions if s["month"] == m and s["tool"] == t) for m in months]
            for t in TOOLS}
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    bottom = [0] * len(months)
    x = range(len(months))
    for t in TOOLS:
        ax.bar(x, data[t], bottom=bottom, color=TOOL_COLOR[t], width=0.72,
               edgecolor="white", linewidth=1.0, label=t)
        bottom = [b + v for b, v in zip(bottom, data[t])]
    for i, tot in enumerate(bottom):
        ax.text(i, tot + max(bottom) * 0.02, str(tot), ha="center", va="bottom", fontsize=7, color="#191919")
    labels = [S.MONTHS[int(m[5:7]) - 1] + ("\n" + m[:4] if i == 0 or m[:4] != months[i - 1][:4] else "")
              for i, m in enumerate(months)]
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Sessions")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(bottom) * 1.12)
    # legend above the plot, clear of the bar labels
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7.5,
              borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "sessions-by-month.svg"), metadata={"Date": None})
    plt.close(fig)

    people = Counter()
    for s in sessions:
        people[s["person"] or s["requester"] or "not recorded"] += 1
    order = [p for p, _ in people.most_common()]
    fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(order) + 0.7))
    left = [0] * len(order)
    y = list(range(len(order)))[::-1]
    for t in TOOLS:
        vals = [sum(1 for s in sessions if (s["person"] or s["requester"] or "not recorded") == p
                    and s["tool"] == t) for p in order]
        ax.barh(y, vals, left=left, color=TOOL_COLOR[t], height=0.66, edgecolor="white",
                linewidth=1.0, label=t)
        left = [a + b for a, b in zip(left, vals)]
    for yy, tot in zip(y, left):
        ax.text(tot + max(left) * 0.015, yy, str(tot), va="center", fontsize=7, color="#191919")
    ax.set_yticks(y, order)
    ax.set_xlabel("Sessions")
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(left) * 1.12)
    ax.legend(frameon=False, ncol=3, loc="lower right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "sessions-by-person.svg"), metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- HTML

def link(url, text):
    if not url:
        return esc(text)
    return f'<a href="{esc(url, quote=True)}">{esc(text)}</a>'


def companion_link(sid):
    """The row's section in the companion, in GitHub's view of the file at COMPANION_COMMIT
    (GitHub shows the file's source, so the link goes to the line where the section starts)."""
    return f"{COMPANION_URL}#L{COMPANION_LINE[sid]}"


def short_gh(url):
    m = re.search(r"/(issues|pull)/(\d+)(?:#(issuecomment|discussion_r|pullrequestreview)-?(\d+))?", url or "")
    if not m:
        return "GitHub" if url else ""
    kind = {"issuecomment": "comment", "discussion_r": "review comment",
            "pullrequestreview": "review"}.get(m.group(3) or "", "")
    return f"#{m.group(2)}" + (f" {kind}" if kind else "")


ROW_OF = {}  # GitHub item id or Edison task id prefix -> row, filled in main()


def fill(template, values):
    """Fill {{name}} from values; {{row:ID}} becomes a link to the row whose prompt or
    posted output is the GitHub item ID; {{edison:abcd1234}} to the Edison task's row."""
    def ref(m):
        kind, key = m.group(1), m.group(2)
        sid = ROW_OF.get((kind, key))
        if not sid:
            raise KeyError(f"text template refers to {kind} {key}, which is in no row")
        return link("#p-" + sid, sid)

    def sub(m):
        k = m.group(1)
        if k not in values:
            raise KeyError(f"text template asks for {{{{{k}}}}}, which build_history.py does not compute")
        return str(values[k])
    template = re.sub(r"\{\{(row|edison):([0-9a-f]+)\}\}", ref, template)
    return re.sub(r"\{\{(\w+)\}\}", sub, template)


PERIODS = [("p1", "2025-06", "2025-07"), ("p2", "2026-05", "2026-07"),
           ("p3", "2026-09", "2026-10"), ("p4", "2026-12", "2027-02")]


def period_values(sessions):
    """Per-period counts for the history text: p1_n, p1_claude, p1_people, ..."""
    out = {}
    for name, lo, hi in PERIODS:
        ss = [s for s in sessions if lo <= s["month"] < hi]
        out[f"{name}_n"] = len(ss)
        for tool, short in (("Claude Code", "claude"), ("GitHub Copilot", "copilot"),
                            ("Edison Scientific", "edison")):
            out[f"{name}_{short}"] = sum(1 for s in ss if s["tool"] == tool)
        people = Counter(s["person"] for s in ss if s["person"])
        out[f"{name}_people"] = ", ".join(f"{p} {n}" for p, n in people.most_common())
        out[f"{name}_baird"] = people.get("S. G. Baird", 0)
        out[f"{name}_others"] = sum(n for p, n in people.items() if p != "S. G. Baird")
    return out


def session_row(s):
    fu = s["followup"]
    if fu:
        f = (f'{esc(fu["date"])}, {esc(fu["user"])}: '
             + (f'next request {link("#p-" + fu["next_sid"], fu["next_sid"])}'
                if fu["next_sid"] else f'“{esc(fu["text"])}”')
             + f' ({link(fu["url"], short_gh(fu["url"]))})')
    elif s["thread"] is None:
        e = s.get("edison") or {}
        if e.get("parent_sid"):
            f = "no thread; submitted during " + link("#p-" + e["parent_sid"], e["parent_sid"])
        elif e.get("committed_by_sid"):
            f = "no thread; files committed by " + link("#p-" + e["committed_by_sid"], e["committed_by_sid"])
        else:
            f = "no thread"
    else:
        f = "none in the thread"
    if s["merged"]:
        f += f'; PR merged {esc(s["merged"][0])}'
    pl = s["permalink"]
    return (
        f'<tr id="t-{s["sid"]}"><td class="sid">{link("#p-" + s["sid"], s["sid"])}</td>'
        f'<td class="date">{esc(s["date"])}</td>'
        f'<td>{esc(s["requester"] or "not recorded")}'
        + ('<br><span class="model">text by local Claude Code</span>' if s.get("local_draft") is not None else "")
        + '</td>'
        f'<td>{esc(s["tool_label"])}<br><span class="model">{esc(s["model_label"]).replace("_", "_<wbr>")}</span></td>'
        f'<td>{esc(s["request"])}</td><td>{esc(s["result"])}</td>'
        f'<td>{esc(s["came_of_it"])}</td><td>{f}</td>'
        f'<td class="links">{link(s["prompt_url"], short_gh(s["prompt_url"]) or "link")}'
        f'<br>{link(companion_link(s["sid"]), "full text")}</td>'
        f'<td class="perma">{esc(pl.replace(S.ARCHIVE_DOI + ", " + S.ARCHIVE_FILE + ", ", ""))}</td></tr>'
    )


PRE_COLS = 105      # characters of 7.4 pt DejaVu Sans Mono that fit the text width (A4)


def pre(text):
    """A <pre> block; hard-wrapped text slightly wider than the box is set smaller so
    its lines do not wrap raggedly. The text itself is unchanged."""
    lines = sorted(len(x) for x in text.split("\n") if x.strip())
    style = ""
    if lines:
        wide = lines[-1] if lines[-1] <= 150 else lines[int(len(lines) * 0.9)]
        if PRE_COLS < wide <= 150:
            style = f' style="font-size: {max(5.4, 7.4 * PRE_COLS / wide):.2f}pt"'
    return f"<pre{style}>{esc(text)}</pre>"


LOCAL_NOTE = ("Drafted by a local Claude Code session: S. G. Baird gave a shorter prompt to a Claude Code "
              "session on his computer, which wrote this request and posted it from his account. The "
              "request's own footnote says so and quotes his words, given first below; the text that "
              "was posted, and that the tool received, follows word for word. The local session's log is "
              "not public (Section 5).")
LOCAL_LABEL = "S. G. Baird's words, as the footnote of the request quotes them"
# A drafted request whose footnote holds no quotation (it points to the request it repeats).
LOCAL_NOTE_NO_QUOTE = ("Drafted by a local Claude Code session, which wrote this request and posted it from "
                       "S. G. Baird's account. The request's own footnote says so. It quotes no words of his: "
                       "it points to the request that this one repeats, whose footnote quotes them. The "
                       "footnote is given first below; the text that was posted, and that the tool received, "
                       "follows word for word. The local session's log is not public (Section 5).")
LOCAL_LABEL_NO_QUOTE = "The footnote of the request, which quotes no words of S. G. Baird"


def local_labels(s):
    """The note and the label for the footnote of a drafted request."""
    if re.search(r'(?m)^\s*>|"', s["local_draft"]):
        return LOCAL_NOTE, LOCAL_LABEL
    return LOCAL_NOTE_NO_QUOTE, LOCAL_LABEL_NO_QUOTE


def local_draft_html(s):
    """The two texts of a request drafted by the local Claude Code session."""
    note, label = local_labels(s)
    return (f'<div class="pnote local-note">{esc(note)}</div>'
            f'<div class="plabel">{label}:</div>'
            + pre(s["local_draft"]) +
            '<div class="plabel">The request as posted (written by the local Claude Code session):</div>')


def prompt_block(s, rec):
    head = (f'<div class="pmeta"><b>{s["sid"]}</b> · {esc(s["start"].replace("T", " ").replace("Z", " UTC"))}'
            f' · {esc(s["requester"] or "requester not recorded")} · {esc(s["tool_label"])}'
            f' ({esc(s["model_label"])}) · {link(s["prompt_url"], "GitHub")}'
            f' · permalink: {esc(s["permalink"] or "none")}'
            f' · {link(companion_link(s["sid"]), "outputs in full")}'
            f' · {link("#t-" + s["sid"], "table row")}</div>')
    parts = [f'<div class="prompt" id="p-{s["sid"]}">', head]
    if s.get("cli"):
        for t, p in s["cli"]["prompts"]:
            parts.append(f'<div class="plabel">At {esc(t)} into the session:</div>{pre(p)}')
    elif s["prompt_text"]:
        if s.get("local_draft") is not None:
            parts.append(local_draft_html(s))
        if s["prompt_first_text"] is not None:
            parts.append('<div class="plabel">As first posted:</div>'
                         + pre(s["prompt_first_text"]) +
                         '<div class="plabel">As archived (edited later):</div>')
        parts.append(pre(s["prompt_text"]))
        for extra in s["prompt_items"][1:]:
            if extra["kind"] == "review_comment":
                parts.append(f'<div class="plabel">Review comment on <code>{esc(extra.get("path") or "")}</code>'
                             f' ({link(S.item_url(extra), "GitHub")}, id {extra["id"]}):</div>'
                             + pre(extra.get("body") or ""))
    else:
        label = s["request"] or "No prompt text in the record"
        parts.append(f'<div class="plabel">{esc(label)}{"" if label[-1:] in ".?!…" else "."}</div>')
    notes = "; ".join(s["notes"])
    if notes:
        parts.append(f'<div class="pnote">Record note: {esc(notes)}.</div>')
    fu = s["followup"]
    checked = (f'{esc(fu["user"])} on {esc(fu["date"])}: “{esc(fu["text"])}” ({link(fu["url"], short_gh(fu["url"]))})'
               if fu else "not recorded")
    e = s.get("edison") or {}
    if not fu and s["thread"] is None:
        checked = ("no thread of its own; submitted during " + link("#p-" + e["parent_sid"], e["parent_sid"])
                   if e.get("parent_sid") else
                   "no thread of its own; files committed by " + link("#p-" + e["committed_by_sid"], e["committed_by_sid"])
                   if e.get("committed_by_sid") else "no thread of its own; not recorded")
    kept = ("commits named in the reply are in the history of " + ", ".join(s["kept_in"])
            if s["kept_in"] else "no commit named in the reply is in main or the revision branch"
            if s["commits"] else "no commit named in the reply")
    if e:
        kept = (f"the task files are in the repository from commit {e['first_commit'][:7]}"
                if e.get("first_commit") else "not recorded")
    parts.append(
        '<div class="pout">'
        f'<b>Output:</b> {esc(s["result"])} ({esc(s["came_of_it"])}). '
        f'<b>Next recorded comment by a person:</b> {checked}. '
        f'<b>Kept:</b> {esc(kept)}{"; PR merged " + esc(s["merged"][0]) if s["merged"] else ""}. '
        f'<b>Reason for accepting or rejecting:</b> not recorded.</div></div>')
    return "\n".join(parts)


CSS = """
@page { size: A4; margin: 0.85in 0.8in 0.8in 0.8in; }
@page wide { size: A4 landscape; margin: 0.45in 0.45in 0.6in 0.45in; }
html { font-family: 'Liberation Serif', 'DejaVu Serif', 'Noto Color Emoji', serif; font-size: 10.5pt;
       line-height: 1.38; color: #111; }
body { margin: 0; }
h1 { font-size: 15pt; line-height: 1.25; margin: 0 0 6pt; }
h2 { font-size: 13pt; margin: 18pt 0 6pt; break-after: avoid; }
h3 { font-size: 11pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 0 0 7pt; text-align: justify; hyphens: auto; }
a { color: #1a4f9c; text-decoration: none; }
code, pre, .mono { font-family: 'DejaVu Sans Mono', 'Noto Color Emoji', monospace; }
code { font-size: 0.86em; }
.authors { margin: 0 0 2pt; } .affil { font-size: 9.5pt; color: #333; margin-bottom: 12pt; }
.toc { font-size: 10pt; margin: 6pt 0 10pt; break-inside: avoid; } .toc div { margin: 1pt 0; }
.toc .pg { float: right; }
table.counts { border-collapse: collapse; font-size: 8.5pt; margin: 4pt 0 10pt; }
table.counts th, table.counts td { border-bottom: 0.5pt solid #bbb; padding: 1.5pt 6pt; text-align: left;
  vertical-align: top; }
table.counts .num { text-align: right; }
table.counts thead th { border-bottom: 0.9pt solid #333; }
figure { margin: 8pt 0 10pt; break-inside: avoid; } figure img { width: 100%; }
figcaption { font-size: 9pt; }
.wide { page: wide; }
table.sessions { border-collapse: collapse; width: 100%; font-size: 6.6pt; line-height: 1.22; }
table.sessions thead { display: table-header-group; }
table.sessions th { text-align: left; border-bottom: 0.9pt solid #333; padding: 2pt 3pt; vertical-align: bottom; }
table.sessions td { border-bottom: 0.4pt solid #ccc; padding: 2pt 3pt; vertical-align: top;
                    overflow-wrap: anywhere; }
table.sessions tr { break-inside: avoid; }
table.sessions .sid { white-space: nowrap; } table.sessions .date { white-space: nowrap; }
table.sessions .model { color: #555; } table.sessions .perma { font-family: 'DejaVu Sans Mono', monospace; font-size: 5.8pt; }
.thread { break-inside: avoid-page; }
.thread h3 { font-size: 10.5pt; margin-top: 14pt; border-bottom: 0.6pt solid #999; }
.prompt { margin: 6pt 0 10pt; }
.pmeta { font-size: 8pt; color: #333; margin-bottom: 2pt; break-inside: avoid; break-after: avoid; }
h2, h3, h4 { break-after: avoid; break-inside: avoid; }
pre { orphans: 3; widows: 3; }
.nowrap { white-space: nowrap; }
.plabel { font-size: 8pt; font-style: italic; margin: 3pt 0 1pt; break-after: avoid; }
pre { font-size: 7.4pt; line-height: 1.28; white-space: pre-wrap; overflow-wrap: anywhere;
      background: #f6f6f6; border-left: 1.5pt solid #bbb; padding: 3pt 5pt; margin: 0 0 3pt; }
.pnote, .pout { font-size: 8pt; margin-top: 2pt; }
.para-note { background: #fbf7e9; border-left: 1.5pt solid #c9b56b; padding: 2pt 5pt; margin: 2pt 0 3pt;
             break-after: avoid; }
.pout { color: #222; }
.local-note { background: #eef4fb; border-left: 1.5pt solid #7fa7d6; padding: 2pt 5pt; margin: 2pt 0 3pt;
              break-after: avoid; break-inside: avoid; }
table.counts { break-inside: avoid; }
p.small { break-after: avoid; }
.supp { font-size: 10pt; font-weight: bold; margin: 0 0 4pt; }
.box { border: 0.6pt solid #999; padding: 5pt 8pt; margin: 6pt 0 10pt; font-size: 9.5pt; break-inside: avoid; }
ul { margin: 0 0 7pt 0; padding-left: 16pt; } li { margin: 0 0 3pt; text-align: justify; }
.small { font-size: 9pt; }
.guide p { margin-bottom: 5pt; }
.keep { break-inside: avoid; }
p.cap { break-after: avoid; }
table.dindex, table.dpara { width: 100%; font-size: 7.4pt; line-height: 1.24; }
table.dindex td, table.dpara td { overflow-wrap: anywhere; }
table.dindex thead, table.dpara thead { display: table-header-group; }
table.dindex tr, table.dpara tr { break-inside: avoid; }
table.dindex .date, table.dpara .date { white-space: nowrap; }
"""


def shingles(text, n=QUOTE_WORDS):
    w = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def review_shingles(rec):
    """The runs of QUOTE_WORDS words of the editor's and reviewers' comments: the quoted
    blocks of the comment that posted the reviews (REVIEWS_ITEM) and the comments as the
    response letter quotes them, leaving out runs that are also in the manuscript or in the
    submitted version the reviewers read."""
    src = rec.items.get(REVIEWS_ITEM)
    if src is None:
        raise SystemExit(f"the comment with the reviews, {REVIEWS_ITEM}, is not in the record")
    body = src.get("body") or ""
    quoted = "\n".join(ln.lstrip("> ") for ln in body.splitlines() if ln.startswith(">"))
    ref = shingles(quoted if quoted.strip() else body)
    # the comments as the response letter quotes them (its comment environments)
    letter = open(os.path.join(HERE, "..", "revision", "response-to-reviewers.tex"), encoding="utf-8").read()
    ref |= shingles("\n".join(re.findall(r"\\begin\{comment\}([\s\S]*?)\\end\{comment\}", letter)))
    # phrases of the manuscript itself (its title, the task it uses) are not the reviewers' words
    for f in ("manuscript.tex", os.path.join("revision", "manuscript_v0_submitted.tex")):
        ref -= shingles(open(os.path.join(HERE, "..", f), encoding="utf-8").read())
    return ref


def session_texts(s):
    """Every text of a session that the PDF or the companion prints."""
    texts = [s["prompt_text"] or "", s.get("prompt_first_text") or "", s.get("local_draft") or ""]
    texts += [o.get("body") or "" for o in s["outputs"] if not o.get("withheld")]
    texts += [s.get("request") or "", s.get("result") or "", (s.get("followup") or {}).get("text") or ""]
    return texts


def reviewer_quotes(sessions, ref):
    """Mark the sessions whose prompt or outputs quote the editor's or reviewers' comments:
    a run of QUOTE_WORDS words in common with review_shingles()."""
    for s in sessions:
        hits = set()
        for t in session_texts(s):
            hits |= shingles(t) & ref
        if hits:
            s["quotes_reviewers"] = len(hits)


def omit_text(key, text):
    """The text of record `key` with the quoted comments replaced by a note (REVIEWS=omit)."""
    if not text or key not in OMIT_RULES:
        return text
    rx, note = OMIT_RULES[key]

    def sub(m):
        body = m.group(0)
        return note + body[len(body.rstrip("\r\n")):]
    return re.sub(rx, sub, text)


def omit_reviews(sessions, rec):
    """REVIEWS=omit: apply OMIT_RULES to the records and to the sessions built from them."""
    for key in OMIT_RULES:
        it = rec.items.get(key)
        if it is not None:
            it["body"] = omit_text(key, it.get("body"))
            for e in rec.edits.get(it.get("node_id"), []):
                e["text"] = omit_text(key, e.get("text"))
    for s in sessions:
        keys = [(it["kind"], it["id"]) for it in s["prompt_items"][:1]]
        if s.get("edison"):
            keys.append(("edison", s["edison"]["task_id"]))
        for k in keys:
            s["prompt_text"] = omit_text(k, s["prompt_text"])
            s["prompt_first_text"] = omit_text(k, s["prompt_first_text"])
            s["local_draft"] = omit_text(k, s.get("local_draft"))
        for o in s["outputs"]:
            o["body"] = omit_text((o.get("kind"), o.get("id")), o.get("body"))


def check_omitted(sessions, ref):
    """After omit_reviews and derive: no printed text repeats a run of the comments."""
    left = [s["sid"] for s in sessions if any(shingles(t) & ref for t in session_texts(s))]
    if left:
        raise SystemExit("REVIEWS=omit: these rows still quote the reviews; add a rule to OMIT_RULES: "
                         + ", ".join(left))


def counts_tables(c, sessions):
    rows = []
    rows.append("<table class=\"counts\"><thead><tr><th>Tool and access route</th><th class=num>Sessions</th>"
                "<th class=num>With commits</th><th class=num>Commits kept</th></tr></thead><tbody>")
    for lab, n in c["by_tool_label"].most_common():
        wc = sum(1 for s in sessions if s["tool_label"] == lab and s["commits"])
        kp = sum(1 for s in sessions if s["tool_label"] == lab and s["kept_in"])
        rows.append(f"<tr><td>{esc(lab)}</td><td class=num>{n}</td><td class=num>{wc}</td><td class=num>{kp}</td></tr>")
    rows.append(f"<tr><td><b>All</b></td><td class=num><b>{c['n_sessions']}</b></td><td class=num><b>{c['with_commits']}</b></td>"
                f"<td class=num><b>{c['kept']}</b></td></tr></tbody></table>")
    t1 = "".join(rows)

    rows = ["<table class=\"counts\"><thead><tr><th>Tool</th><th>Model (and where the record gives it)</th>"
            "<th class=num>Sessions</th></tr></thead><tbody>"]
    for (tool, model), n in sorted(c["by_model"].items(), key=lambda kv: (TOOLS.index(kv[0][0]), -kv[1])):
        rows.append(f"<tr><td>{esc(tool)}</td><td>{esc(model)}</td><td class=num>{n}</td></tr>")
    rows.append("</tbody></table>")
    t2 = "".join(rows)

    months = sorted(c["by_month_tool"])
    rows = ["<table class=\"counts\"><thead><tr><th>Month</th>"
            + "".join(f"<th class=num>{esc(t)}</th>" for t in TOOLS) + "<th class=num>All</th></tr></thead><tbody>"]
    for m in months:
        vals = [c["by_month_tool"][m][t] for t in TOOLS]
        rows.append(f"<tr><td>{S.MONTHS[int(m[5:7]) - 1]} {m[:4]}</td>"
                    + "".join(f"<td class=num>{v}</td>" for v in vals) + f"<td class=num>{sum(vals)}</td></tr>")
    rows.append("</tbody></table>")
    t3 = "".join(rows)

    rows = ["<table class=\"counts\"><thead><tr><th>Person</th><th>GitHub handles</th>"
            + "".join(f"<th class=num>{esc(t)}</th>" for t in TOOLS) + "<th class=num>All</th></tr></thead><tbody>"]
    handles = defaultdict(Counter)
    for s in sessions:
        handles[s["person"] or s["requester"] or "not recorded"][s["requester"] or "none"] += 1
    for who, ct in sorted(c["by_person_tool"].items(), key=lambda kv: -sum(kv[1].values())):
        hs = ", ".join(f"{h} ({n})" for h, n in handles[who].most_common())
        vals = [ct[t] for t in TOOLS]
        rows.append(f"<tr><td>{esc(who)}</td><td>{esc(hs)}</td>"
                    + "".join(f"<td class=num>{v}</td>" for v in vals) + f"<td class=num>{sum(vals)}</td></tr>")
    rows.append("</tbody></table>")
    t4 = "".join(rows)
    return t1, t2, t3, t4


def build_main_html(sessions, rec, c, values, texts):
    t1, t2, t3, t4 = counts_tables(c, sessions)
    values = dict(values, table_tools=t1, table_models=t2, table_months=t3, table_people=t4)
    out = ["<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
           f"<title>{esc(TITLE)}</title>"
           f"<style>{CSS}</style></head><body>"]
    out.append(fill(texts["front"], values))
    out.append(fill(texts["summary"], values))
    # session table
    out.append('<section class="wide"><h2 id="sec-table">2. Session table</h2>')
    out.append(fill(texts["table_intro"], values))
    out.append('<table class="sessions"><colgroup><col style="width:3.2%"><col style="width:5.6%">'
               '<col style="width:6.6%"><col style="width:8.8%"><col style="width:17%"><col style="width:17%">'
               '<col style="width:12.6%"><col style="width:14.4%"><col style="width:6.4%"><col style="width:8.4%">'
               '</colgroup><thead><tr><th>Row</th><th>Date (UTC)</th><th>Asked by</th><th>Tool, model</th>'
               '<th>Request (first words)</th><th>Result (first heading or line)</th><th>What came of it</th>'
               '<th>Next recorded comment by a person</th><th>Links</th><th>Permalink (Zenodo id)</th></tr></thead><tbody>')
    for s in sessions:
        out.append(session_row(s))
    out.append("</tbody></table></section>")
    # prompts by thread
    out.append('<h2 id="sec-prompts">3. Prompts word for word, by thread</h2>')
    out.append(fill(texts["prompts_intro"], values))
    groups = defaultdict(list)
    for s in sessions:
        if s["tool"] == "Edison Scientific":
            g = ("zz-edison", "Edison Scientific tasks (task files on every branch)")
        elif s.get("cli") or s["status"] == "commits only":
            g = ("zz-local", "Local command-line sessions (commits only)")
        else:
            g = (f"{s['thread']:05d}", f"{S.thread_label(rec, s['thread'])}: {thread_title(rec, s['thread'])}")
        groups[g].append(s)
    for (key, title) in sorted(groups):
        ss = groups[(key, title)]
        n = ss[0]["thread"]
        url = S.thread_url(rec, n) if not key.startswith("zz") else ""
        out.append(f'<h3 id="th-{esc(key)}">{link(url, title) if url else esc(title)}'
                   f' <span class="small nowrap">({len(ss)} session{"s" if len(ss) != 1 else ""})</span></h3>')
        for s in ss:
            out.append(prompt_block(s, rec))
    out.append(fill(texts["outputs"], values))
    out.append(fill(texts["missing"], values))
    out.append("</body></html>")
    return "\n".join(out)


COMPANION_CSS = (
    "body{font-family:'Liberation Serif',Georgia,serif;max-width:60rem;margin:2rem auto;padding:0 1rem;"
    "line-height:1.4;color:#111} pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.35 'DejaVu Sans Mono',"
    "monospace;background:#f6f6f6;border-left:3px solid #bbb;padding:.4rem .6rem} .meta{font-size:.85rem;color:#333}"
    " section{border-top:1px solid #999;margin-top:1.6rem;padding-top:.4rem} h2{font-size:1.1rem;margin:.2rem 0}"
    " h3{font-size:.95rem;margin:.8rem 0 .2rem} a{color:#1a4f9c}"
    " h1.part{font-size:1.45rem;margin:2.4rem 0 .6rem;padding-top:.6rem;border-top:3px double #555}"
    " .entry{margin:.9rem 0 .2rem} .entry h3{font-weight:normal;font-size:.9rem;margin:0 0 .15rem}"
    " .entry .note{font-size:.85rem;color:#333;margin:.1rem 0 .2rem}"
    " .para{background:#fbf7e9;border-left:3px solid #c9b56b;padding:.4rem .6rem;margin:.2rem 0}"
    " .ai{font-size:.85rem;color:#444;margin:.5rem 0 .5rem 1.2rem;font-style:italic}"
    " table.tidx,table.left{border-collapse:collapse;font-size:.85rem;width:100%}"
    " table.tidx td,table.tidx th,table.left td,table.left th{border-bottom:1px solid #ccc;padding:.15rem .35rem;"
    "text-align:left;vertical-align:top} .nowrap{white-space:nowrap}"
)


def build_companion(sessions, rec, values, texts):
    out = ["<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
           f"<title>{esc(TITLE)}: companion file</title>"
           f"<style>{COMPANION_CSS}</style></head><body>"]
    out.append("<h1>Companion to Part 2 of the Supplementary Information: the AI prompts and posted outputs "
               "in full</h1>")
    out.append(fill(texts["companion_intro"], values))
    # ---- the sessions
    out.append('<h1 class="part" id="sessions">Prompts and posted outputs, by session</h1>')
    out.append(fill(texts["part1_intro"], values))
    for s in sessions:
        out.append(f'<section id="{s["sid"]}"><h2>{s["sid"]} · {esc(s["start"])} · '
                   f'{esc(s["tool_label"])} ({esc(s["model_label"])}) · '
                   f'{esc(s["requester"] or "requester not recorded")}</h2>')
        th = f'{S.thread_label(rec, s["thread"])}: {thread_title(rec, s["thread"])}' if s["thread"] else ""
        back = ""
        out.append(f'<div class="meta">{esc(th)} · {link(s["prompt_url"], "request on GitHub")} · '
                   f'permalink: {esc(s["permalink"] or "none")} · status: {esc(s["status"])}'
                   + (f' · runs: {", ".join(esc(r) for r in s["run_ids"])}' if s["run_ids"] else "")
                   + (f' · commits: {", ".join(link(S.GH + "/commit/" + c, c[:7]) for c in s["commits"])}'
                      if s["commits"] else "") + back + "</div>")
        if s.get("cli"):
            for t, p in s["cli"]["prompts"]:
                out.append(f"<h3>Prompt at {esc(t)}</h3><pre>{esc(p)}</pre>")
        else:
            if s["prompt_first_text"] is not None:
                out.append(f"<h3>Prompt as first posted</h3><pre>{esc(s['prompt_first_text'])}</pre>")
            if s["prompt_text"]:
                if s.get("local_draft") is not None:
                    note, label = local_labels(s)
                    out.append(f'<p class="para">{esc(note)}</p>'
                               f"<h3>{label}</h3>"
                               f"<pre>{esc(s['local_draft'])}</pre>")
                out.append(f"<h3>Prompt{' as archived' if s['prompt_first_text'] is not None else ''}"
                           f"{' (as posted, written by the local Claude Code session)' if s.get('local_draft') is not None else ''}</h3>"
                           f"<pre>{esc(s['prompt_text'])}</pre>")
            for extra in s["prompt_items"][1:]:
                out.append(f"<h3>Review comment on <code>{esc(extra.get('path') or '')}</code> "
                           f"({link(S.item_url(extra), 'GitHub')}, id {extra['id']})</h3>"
                           f"<pre>{esc(extra.get('body') or '')}</pre>")
        if s["notes"]:
            out.append(f'<div class="meta">Record note: {esc("; ".join(s["notes"]))}.</div>')
        for i, o in enumerate(s["outputs"], 1):
            when = o.get("created_at") or o.get("submitted_at") or ""
            label = {"issue_comment": "comment", "review_comment": "review comment", "review": "review",
                     "edison_answer": "Edison answer file", "cli_reply": "Copilot CLI reply"}.get(o["kind"], o["kind"])
            extra = f' at {esc(o.get("offset"))} into the session' if o.get("offset") else ""
            out.append(f"<h3>Output {i}: {esc(label)} by {esc(o.get('user') or '')}{extra}, {esc(when)} · "
                       f"{link(o.get('url', ''), 'GitHub')}"
                       + (f" · permalink: {esc(permalink(o))}" if o.get("kind") in S.ITEM_KINDS else "")
                       + "</h3>")
            out.append(f"<pre>{esc(o.get('body') or '')}</pre>")
        if not s["outputs"]:
            out.append("<p><i>No output recorded.</i></p>")
        out.append("</section>")
    out.append("</body></html>")
    return "\n".join(out)


def extra_redaction_counts(archive):
    """Matches of each rule in redactions.tsv in the latest copy of every item (the copy
    the build uses: the archive's, else the pending one), by the rule's key."""
    from redact import count_extra
    latest = {}
    pending = S.read_jsonl(os.path.join(HERE, "data", "post-archive.jsonl"))
    for r in S.read_jsonl_gz(archive) + pending:
        if r.get("kind") not in S.ITEM_KINDS:
            continue
        key = (r["kind"], r["id"])
        if r.get("source") == "github-pending" and key in latest:
            continue
        old = latest.get(key)
        if old is None or r["captured"] >= old["captured"]:
            latest[key] = r
    tot = Counter()
    for r in latest.values():
        for f in ("body", "title"):
            tot.update(count_extra(r.get(f) or ""))
    return tot


def main():
    archive = sys.argv[1]
    got = md5(archive)
    if got != ARCHIVE_MD5:
        print(f"warning: archive md5 {got} is not the version this history cites ({ARCHIVE_MD5})")
    rec = S.Records(archive, os.path.join(HERE, "data", "post-archive.jsonl"))
    commits = S.load_commits(os.path.join(HERE, "data", "commits.tsv"))
    S_commits.update(commits)
    sc = defaultdict(list)
    scp = os.path.join(HERE, "data", "session-commits.tsv")
    if os.path.exists(scp):
        with open(scp, encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                sc[row["session_key"]].append(row["sha"])
    sessions = S.build_sessions(rec, commits, os.path.join(HERE, "data", "edison-tasks.jsonl"),
                                None, session_commits=sc)
    ref = review_shingles(rec)
    reviewer_quotes(sessions, ref)
    if REVIEWS == "omit":
        omit_reviews(sessions, rec)
    derive(sessions, rec, commits)
    if REVIEWS == "omit":
        check_omitted(sessions, ref)
    c = counts(sessions, rec)

    pending_items = [r for r in rec.pending_recs if r["kind"] in S.ITEM_KINDS]
    fetched = max((r["captured"] for r in rec.pending_recs), default="")
    build_date = fetched[:10]
    # the cutoff: the time of the GitHub fetch, in UTC and in Mountain Standard Time (UTC-7 in December)
    if fetched:
        from datetime import datetime, timedelta
        t = datetime.strptime(fetched, "%Y-%m-%dT%H:%M:%SZ")
        mt = t - timedelta(hours=7)
        fetch_time = (f"{t:%H:%M} UTC on {t:%Y-%m-%d} ({mt:%-I:%M} "
                      f"{'am' if mt.hour < 12 else 'pm'}"
                      + (f" on {mt:%Y-%m-%d}" if mt.date() != t.date() else "")
                      + " Mountain Standard Time)")
    else:
        fetch_time = ""
    values = {
        "archive_doi": S.ARCHIVE_DOI, "archive_concept_doi": S.ARCHIVE_CONCEPT_DOI,
        "archive_file": S.ARCHIVE_FILE, "build_date": build_date, "fetch_time": fetch_time,
        "n_sessions": c["n_sessions"], "output_mchars": f"{c['output_chars'] / 1e6:.1f}",
        "output_kchars": f"{c['output_chars'] / 1e3:,.0f}",
        "prompt_kchars": f"{c['prompt_chars'] / 1e3:.0f}", "n_pending": c["pending"],
        "n_pending_items": len(pending_items),
        "n_with_commits": c["with_commits"], "n_kept": c["kept"], "n_no_followup": c["no_followup"], "n_no_thread": c["no_thread"],
    }
    for lab, n in c["by_tool_label"].items():
        values["n_" + re.sub(r"\W+", "_", lab.lower()).strip("_")] = n
    for t, n in c["by_tool"].items():
        values["n_tool_" + re.sub(r"\W+", "_", t.lower()).strip("_")] = n
    for (lab, st), n in c["by_status"].items():
        values["n_" + re.sub(r"\W+", "_", (lab + " " + st).lower()).strip("_")] = n
    # numbers quoted in the hand-written sections
    def rows_of(pred):
        return [s for s in sessions if pred(s)]
    ered = Counter()
    for x in sessions:
        if x["tool"] == "Edison Scientific":
            for t in [x["prompt_text"] or ""] + [o.get("body") or "" for o in x["outputs"]]:
                ered.update(re.findall(r"\[REDACTED ([^\]]+)\]", t))
    values["edison_redactions"] = (" and ".join(
        f"{n} {lab}{'es' if lab.endswith('ss') and n != 1 else 's' if n != 1 else ''}"
        for lab, n in ered.most_common()) or "nothing")
    cli = [x for x in sessions if x.get("cli")]
    values["cli_sid"] = link("#p-" + cli[0]["sid"], cli[0]["sid"]) if cli else "not in the record"
    values["n_edison_noquery"] = len(rows_of(lambda s: s["tool"] == "Edison Scientific" and not s["prompt_text"]))
    values["n_edison_noanswer"] = len(rows_of(lambda s: s["tool"] == "Edison Scientific" and not s["outputs"]))
    values["n_edison_nr"] = len(rows_of(lambda s: s["tool"] == "Edison Scientific" and not s["requester"]))
    values["n_edison_files_only"] = len(rows_of(lambda s: s["tool"] == "Edison Scientific"
                                                and s["edison"].get("committed_by_sid")
                                                and not s["edison"].get("parent_sid")))
    notfound = rows_of(lambda s: any("not found" in n for n in s["notes"]))
    st = Counter((s["tool"], s["status"]) for s in sessions)
    raw = open(archive, "rb").read()
    import gzip as _gz
    rawtext = _gz.decompress(raw).decode("utf-8")
    red = Counter(re.findall(r"\[REDACTED ([^\]]{1,40})\]", rawtext))
    extra_links = 0
    for (kind, _), it in rec.items.items():
        for f in ("body", "title"):
            extra_links += (it.get(f) or "").count("[REDACTED private link]")
    meta = {}
    mp = os.path.join(HERE, "data", "commits-meta.json")
    if os.path.exists(mp):
        meta = json.load(open(mp))
    values.update({
        "first_date": min(s["date"] for s in sessions if s["date"]),
        "last_sid": sessions[-1]["sid"],
        "last_date": max(s["date"] for s in sessions if s["date"]),
        "first_pending_date": min((S.item_time(r)[:10] for r in pending_items), default=""),
        "n_prompts_recorded": sum(1 for s in sessions if s["prompt_text"]),
        "n_local_drafts": sum(1 for s in sessions if s.get("local_draft") is not None),
        "local_draft_rows": ", ".join(link("#p-" + s["sid"], s["sid"]) for s in sessions
                                      if s.get("local_draft") is not None),
        "n_reviewer_rows": sum(1 for s in sessions if s.get("quotes_reviewers")),
        "reviewer_rows": ", ".join(link("#p-" + s["sid"], s["sid"]) for s in sessions if s.get("quotes_reviewers")),
        "reviewer_rows_plain": ", ".join(s["sid"] for s in sessions if s.get("quotes_reviewers")),
        "n_withheld_outputs": sum(1 for s in sessions for o in s["outputs"] if o.get("withheld")),
        "withheld_rows": ", ".join(link("#p-" + s["sid"], s["sid"]) for s in sessions
                                   if any(o.get("withheld") for o in s["outputs"])),
        "n_out_of_scope": len(S.OUT_OF_SCOPE),
        "out_of_scope_threads": (lambda xs: ", ".join(xs[:-1]) + " and " + xs[-1] if len(xs) > 1 else "".join(xs))(
            sorted({S.thread_label(rec, x["thread"]) for x in S.OUT_OF_SCOPE if x["thread"]},
                   key=lambda z: int(z.split("#")[1]))),
        "n_local_out": len(S.LOCAL_OUT),
        "n_cli_replies": sum(len(s["cli"]["replies"]) for s in sessions if s.get("cli")),
        "n_cli_prompts": sum(len(s["cli"]["prompts"]) for s in sessions if s.get("cli")),
        "n_local_claude": sum(1 for s in sessions if s["tool_label"] == "Claude Code CLI (commits only)"),
        "n_local_copilot": sum(1 for s in sessions if s["tool_label"] in ("Copilot CLI (commits only)",
                                                                         "Copilot Autofix")),
        "n_req_notfound": len(notfound),
        "req_notfound_rows": ", ".join(s["sid"] for s in notfound),
        "n_claude_noreply": st[("Claude Code", "no reply recorded")],
        "n_claude_error": st[("Claude Code", "error")],
        "n_claude_stopped": st[("Claude Code", "stopped without a final reply")],
        "n_copilot_failed": st[("GitHub Copilot", "failed")],
        "n_copilot_nofinish": st[("GitHub Copilot", "no finish event")],
        "n_copilot_nowork": st[("GitHub Copilot", "no work session or reply recorded")],
        "n_model_nr": sum(1 for s in sessions if s["model_label"] == "not recorded"),
        "n_claude_commits_no_trailer": sum(1 for c in commits.values() if c["author"] == "claude[bot]"
                                           and not S.trailer_models(c)),
        "n_comment_deleted": sum(1 for e in rec.events.values() if e["event"] == "comment_deleted"),
        "n_edit_records": sum(len(v) for v in rec.edits.values()),
        "archive_redactions": ", ".join(f"{n} {lab}{'es' if lab.endswith('ss') and n != 1 else 's' if n != 1 else ''}"
                                        for lab, n in red.most_common()),
        "n_extra_links": extra_links,
        "n_extra_redacted": len(set(rec.redacted)),
        **{f"n_red_{k}": n for k, n in extra_redaction_counts(archive).items()},
        "n_commits": len(commits),
        "n_branches": meta.get("branches", "all"),
    })
    slug = lambda x: re.sub(r"\W+", "_", x.lower()).strip("_")
    for (tool, m), n in c["by_model"].items():
        values["n_model_" + slug(tool + " " + m)] = n
    # first and last date of the sessions that ran, by tool and access route
    for lab in c["by_tool_label"]:
        ds = sorted(s["date"] for s in sessions if s["tool_label"] == lab and s["date"]
                    and s["status"] != "no reply recorded")
        values["first_" + slug(lab)], values["last_" + slug(lab)] = ds[0], ds[-1]
    for lab in c["by_tool_label"]:
        values["n_" + slug(lab) + "_ran"] = sum(1 for s in sessions if s["tool_label"] == lab
                                                and s["status"] != "no reply recorded")
    drafts = sorted(s["date"] for s in sessions if s.get("local_draft") is not None)
    values["first_local_draft"], values["last_local_draft"] = drafts[0], drafts[-1]
    # who committed to the paper's main files on the revision branch
    pf = Counter()
    pf_last = {}
    with open(os.path.join(HERE, "data", "paper-file-commits.tsv"), encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            who = ("claude" if row["author"] == "claude[bot]" else "copilot"
                   if row["author"] == "copilot-swe-agent[bot]" else "local"
                   if "local Claude Code" in row["author"] else "people")
            key = "pf_" + slug(row["files"]) + "_" + who
            pf[key] += int(row["commits"])
            pf_last[key] = max(pf_last.get(key, ""), row["last"])
    for g in ("manuscript", "response_letter", "figures", "analysis_scripts"):
        for who in ("claude", "copilot", "local", "people"):
            values[f"pf_{g}_{who}"] = pf.get(f"pf_{g}_{who}", 0)
    values["pf_analysis_scripts_people_last"] = pf_last.get("pf_analysis_scripts_people", "")
    for g in ("manuscript", "response_letter", "figures", "analysis_scripts"):
        values[f"pf_{g}_all"] = sum(values[f"pf_{g}_{w}"] for w in ("claude", "copilot", "local", "people"))
    # each ISO date also as "4 June 2025" and "June 2025", for the LaTeX statements
    for k, v in list(values.items()):
        if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            month = ["January", "February", "March", "April", "May", "June", "July", "August",
                     "September", "October", "November", "December"][int(v[5:7]) - 1]
            values[k + "_text"] = f"{int(v[8:])} {month} {v[:4]}"
            values[k + "_month"] = f"{month} {v[:4]}"
    # the companion's fixed-commit link, and the wording that depends on REVIEWS
    values["companion_commit"], values["companion_url"] = COMPANION_COMMIT, COMPANION_URL
    values["companion_file"] = COMPANION
    values["reviews_mode"] = REVIEWS
    if REVIEWS == "keep":
        values["reviews_sentence"] = ("The comments of the editor and the reviewers are kept where a prompt "
                                      f"or an output quotes them ({values['reviewer_rows']}).")
        values["reviews_companion_sentence"] = ("Comments of the journal's editor and reviewers that a prompt "
                                                "or output quotes remain theirs.")
        values["reviews_si_sentence"] = ""
    else:
        values["reviews_sentence"] = ("Where a prompt or an output quotes the comments of the editor and the "
                                      f"reviewers ({values['reviewer_rows']}), the quoted comments are replaced "
                                      "by a note that points to the response letter, which gives them in full "
                                      "with the authors' replies.")
        values["reviews_companion_sentence"] = ("Where a prompt or output quotes comments of the journal's editor "
                                                "and reviewers, they are replaced by a note that points to the "
                                                "response letter.")
        values["reviews_si_sentence"] = ("In this version, where a prompt or an output quotes the comments of the "
                                         "editor and the reviewers, Part~2 and its companion replace them with a "
                                         "note that points to the response letter. ")
    extra_path = os.path.join(HERE, "data", "extra-values.json")
    if os.path.exists(extra_path):
        values.update(json.load(open(extra_path)))

    texts = {}
    for name in ("front", "summary", "table_intro", "prompts_intro", "outputs", "missing",
                 "companion_intro", "part1_intro"):
        p = os.path.join(HERE, "text", f"{name}.html")
        texts[name] = open(p, encoding="utf-8").read() if os.path.exists(p) else f"<p>[{name}]</p>"

    for s in sessions:
        for it in s["prompt_items"]:
            if it.get("id") is not None:
                ROW_OF.setdefault(("row", str(it["id"])), s["sid"])
        for o in s["outputs"]:
            if o.get("kind") in S.ITEM_KINDS and o.get("id") is not None:
                ROW_OF.setdefault(("row", str(o["id"])), s["sid"])
        if s.get("edison"):
            ROW_OF[("edison", s["edison"]["task_id"][:8])] = s["sid"]
    values.update(period_values(sessions))
    hp = os.path.join(HERE, "text", "history.html")
    values["history"] = fill(open(hp, encoding="utf-8").read(), values) if os.path.exists(hp) else ""
    # the Copilot session that ran the Edison search of May 2026 that left no task file
    by_sid = {s["sid"]: s for s in sessions}
    d = by_sid[ROW_OF[("row", "4392375458")]]["date"]
    values["edison_nofile_date"] = d
    values["edison_nofile_date_text"] = (f"{int(d[8:])} " + ["January", "February", "March", "April", "May", "June",
                                         "July", "August", "September", "October", "November",
                                         "December"][int(d[5:7]) - 1] + f" {d[:4]}")
    for tp in sorted(glob.glob(os.path.join(HERE, "text", "statement-*.tex"))):
        def tsub(m):
            if m.group(1) not in values:
                raise KeyError(f"{os.path.basename(tp)} asks for {{{{{m.group(1)}}}}}, which is not computed")
            return str(values[m.group(1)])
        body = re.sub(r"\{\{(\w+)\}\}", tsub, open(tp, encoding="utf-8").read())
        with open(os.path.join(HERE, os.path.basename(tp)), "w", encoding="utf-8") as fh:
            fh.write("% Filled by build_history.py from text/" + os.path.basename(tp)
                     + "; edit the template, not this file.\n" + body)
    figures(sessions, os.path.join(HERE, "figures"))
    os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
    companion = build_companion(sessions, rec, values, texts)
    for i, line in enumerate(companion.split("\n"), 1):
        m = re.match(r'<section id="(S\d+)">', line)
        if m:
            COMPANION_LINE[m.group(1)] = i
    with open(os.path.join(HERE, COMPANION), "w", encoding="utf-8", newline="") as fh:
        fh.write(companion)
    with open(os.path.join(HERE, "build", "ai-history.html"), "w", encoding="utf-8") as fh:
        fh.write(build_main_html(sessions, rec, c, values, texts))

    with open(os.path.join(HERE, "data", "sessions.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "start_utc", "asked_by", "person", "tool", "access_route", "model",
                    "thread", "status", "request_first_words", "result_first_line", "what_came_of_it",
                    "commits", "kept_in", "next_comment_by_a_person", "next_comment_url", "pr_merged",
                    "github_link", "permalink", "drafted_by_local_claude_code", "quotes_reviewers",
                    "output_withheld", "notes"])
        for s in sessions:
            fu = s["followup"] or {}
            w.writerow([s["sid"], s["start"], s["requester"], s["person"], s["tool"], s["route"],
                        s["model_label"], s["thread"] or "", s["status"], s["request"], s["result"],
                        s["came_of_it"], " ".join(x[:7] for x in s["commits"]), "; ".join(s["kept_in"]),
                        (f'{fu.get("date")} {fu.get("user")}: ' + (f'next request {fu["next_sid"]}'
                         if fu.get("next_sid") else fu.get("text", ""))) if fu else "",
                        fu.get("url", ""), (s["merged"] or [""])[0], s["prompt_url"], s["permalink"],
                        "yes" if s.get("local_draft") is not None else "",
                        "yes" if s.get("quotes_reviewers") else "",
                        "yes" if any(o.get("withheld") for o in s["outputs"]) else "",
                        "; ".join(s["notes"])])
    with open(os.path.join(HERE, "data", "prompts.jsonl"), "w", encoding="utf-8") as fh:
        for s in sessions:
            fh.write(json.dumps({
                "row": s["sid"], "key": s["key"],
                "items": [{"kind": it["kind"], "id": it["id"], "source": it.get("source", "")}
                          for it in s["prompt_items"]],
                "prompt": s["prompt_text"], "prompt_as_first_posted": s["prompt_first_text"],
                **({"sterling_prompt_quoted_in_footnote": s["local_draft"]} if s.get("local_draft") is not None else {}),
                **({"quotes_reviewers": True} if s.get("quotes_reviewers") else {}),
                "outputs": [{"kind": o.get("kind"), "id": o.get("id")} for o in s["outputs"]],
                "work_events": [e["id"] for e in ([s["_work"]] if s.get("_work") else [])
                                + s.get("_child_work", [])],
            }, ensure_ascii=False) + "\n")
    cj = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in c.items()
          if k not in ("by_month_tool", "by_person_tool", "by_model", "by_status")}
    cj["by_month_tool"] = {m: dict(v) for m, v in sorted(c["by_month_tool"].items())}
    cj["by_person_tool"] = {p: dict(v) for p, v in c["by_person_tool"].items()}
    cj["by_model"] = [[t, m, n] for (t, m), n in c["by_model"].most_common()]
    cj["by_status"] = [[t, st, n] for (t, st), n in c["by_status"].most_common()]
    cj["values"] = {k: v for k, v in values.items() if not k.startswith("table_")}
    cj["out_of_scope"] = [{"thread": x["thread"], "tool": x["tool"], "start": x["start"],
                           "prompt_url": x.get("prompt_url", "")} for x in S.OUT_OF_SCOPE]
    cj["local_commits_out_of_scope"] = [c["sha"][:7] for c in S.LOCAL_OUT]
    with open(os.path.join(HERE, "data", "counts.json"), "w", encoding="utf-8") as fh:
        json.dump(cj, fh, indent=1, ensure_ascii=False, sort_keys=True)
    print(f"{len(sessions)} sessions in scope ({len(S.OUT_OF_SCOPE)} left out, {len(S.LOCAL_OUT)} local "
          f"AI commits out of scope); outputs {c['output_chars']:,} characters; "
          f"{values['n_local_drafts']} requests drafted by the local session; rows quoting the reviews: "
          f"{values['reviewer_rows_plain'] or 'none'}")


if __name__ == "__main__":
    main()
