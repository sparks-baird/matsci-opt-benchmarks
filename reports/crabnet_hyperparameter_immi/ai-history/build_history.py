#!/usr/bin/env python3
"""Build Supplementary Materials 2: the history of the AI prompts, posted outputs
and technical discussion behind this study.

Reads the public records (see sessions.py and discussion.py) and writes, in this folder:

  build/ai-history.html       the document the PDF is printed from
  ai-history-outputs.html     companion file: Part 1, every prompt and posted output in
                              full; Part 2, every post by a person, by thread
  data/sessions.csv           the session table as data
  data/prompts.jsonl          the exact prompt text of every session (for the checks)
  data/discussion.jsonl       every post by a person: entry in Part 2 or left out, and why
  data/counts.json            the counts quoted in the summary
  figures/*.svg               the figures

Usage, from the repository root:

  curl -sL https://zenodo.org/api/records/25544642/files/conversations-2026.jsonl.gz/content \
      -o /tmp/c.jsonl.gz
  python3 -I jmi/ai-history/build_history.py /tmp/c.jsonl.gz
  bash jmi/ai-history/make_pdf.sh

The narrative sections are hand-written in text/*.html; numbers in them are
written as {{name}} and filled from data/counts.json, so they always match the
records.
"""

import csv
import hashlib
import html
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import sessions as S  # noqa: E402
import discussion as D  # noqa: E402

ARCHIVE_MD5 = "711af174f9ec976351912909fa8469d0"
COMPANION = "ai-history-outputs.html"
TITLE = ("Supplementary Materials 2: History of the AI prompts, posted outputs and technical "
         "discussion behind this study")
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
    t = re.sub(r"@(claude|copilot)(\+[\w.\-]+)?(:\w+)?", "", t, flags=re.I)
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
    replies = [o for o in s["outputs"] if o.get("kind") != "pull_request"]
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
    if s["model_source"] == "commit trailer":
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
        return "Claude Code Action" + (" (print)" if "print" in r else "")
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
            where.append("manuscript branch")
        if any(c["on_jmi"] == "1" for c in cs):
            where.append("JMI branch")
        s["kept_in"] = where
        came = []
        if cs:
            came.append(f"{len(cs)} commit{'s' if len(cs) != 1 else ''} "
                        + ("on its branch (" if s.get("commits_source") == "branch" else "named (")
                        + ", ".join(c["sha"][:7] for c in cs[:3]) + (", …" if len(cs) > 3 else "")
                        + ")")
            came.append("in " + ", ".join(where) if where else "not in main, manuscript or JMI branch")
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
            came.append("answer in " + (s["edison"]["answer_file"] or "no answer file"))
            if s["edison"].get("parent_sid"):
                came.append("submitted during " + s["edison"]["parent_sid"])
            elif s["edison"].get("committed_by_sid"):
                came.append("files committed by " + s["edison"]["committed_by_sid"])
        if not came:
            came.append({"error": "run failed", "no reply recorded": "no reply",
                         "stopped without a final reply": "run stopped",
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
        ax.text(i, tot + 2, str(tot), ha="center", va="bottom", fontsize=7, color="#191919")
    labels = [S.MONTHS[int(m[5:7]) - 1] + ("\n" + m[:4] if i == 0 or m[5:7] == "01" else "")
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
        ax.text(tot + 3, yy, str(tot), va="center", fontsize=7, color="#191919")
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


PERIODS = [("p1", "2026-01", "2026-06"), ("p2", "2026-06", "2026-08"),
           ("p3", "2026-08", "2026-10"), ("p4", "2026-10", "2027-01")]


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
        f'<td>{esc(s["requester"] or "not recorded")}</td>'
        f'<td>{esc(s["tool_label"])}<br><span class="model">{esc(s["model_label"]).replace("_", "_<wbr>")}</span></td>'
        f'<td>{esc(s["request"])}</td><td>{esc(s["result"])}</td>'
        f'<td>{esc(s["came_of_it"])}</td><td>{f}</td>'
        f'<td class="links">{link(s["prompt_url"], short_gh(s["prompt_url"]) or "link")}'
        f'<br>{link(COMPANION + "#" + s["sid"], "full text")}</td>'
        f'<td class="perma">{esc(pl.replace(S.ARCHIVE_DOI + ", " + S.ARCHIVE_FILE + ", ", ""))}</td></tr>'
    )


PRE_COLS = 108      # characters of 7.4 pt DejaVu Sans Mono that fit the text width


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


def paraphrase_prompts(sessions):
    """Replace each block of outside feedback quoted in a listed prompt by its paraphrase
    (data/paraphrased-prompts.tsv; discussion.paraphrase_quotes). The prompt's other lines
    stay word for word. Every listed record must be a paraphrased entry of Part 2
    (data/paraphrased.tsv) and the prompt of exactly one session."""
    listed = D.read_para_prompts()
    para = D.read_paraphrased()
    done = Counter()
    for s in sessions:
        it0 = s["prompt_items"][0] if s["prompt_items"] else None
        if it0 is None or it0.get("id") not in listed:
            continue
        rid = it0["id"]
        if rid not in para:
            raise SystemExit(f"data/paraphrased-prompts.tsv: {rid} is not in data/paraphrased.tsv")
        s["prompt_text"] = D.paraphrase_quotes(s["prompt_text"], listed[rid])
        if s["prompt_first_text"] is not None:
            s["prompt_first_text"] = D.paraphrase_quotes(s["prompt_first_text"], listed[rid])
        s["quotes_paraphrased"] = {"record_id": rid, "outside_person": para[rid]["outside_person"],
                                   "blocks": len(listed[rid])}
        done[rid] += 1
    bad = [rid for rid in listed if done[rid] != 1]
    if bad:
        raise SystemExit(f"data/paraphrased-prompts.tsv: not the prompt of exactly one session: {bad}")


def para_prompt_note(s, where):
    """The note that marks a prompt whose quoted outside feedback is paraphrased."""
    q = s["quotes_paraphrased"]
    return (f'Paraphrased in part: this prompt quotes feedback from outside the team '
            f'({esc(q["outside_person"])}), and each of the {q["blocks"]} quoted blocks is replaced by a '
            f'paraphrase in square brackets, as for the other outside feedback ({where}). '
            f'The rest of the prompt is word for word; the full text is on GitHub, at the link above.')


def prompt_block(s, rec):
    head = (f'<div class="pmeta"><b>{s["sid"]}</b> · {esc(s["start"].replace("T", " ").replace("Z", " UTC"))}'
            f' · {esc(s["requester"] or "requester not recorded")} · {esc(s["tool_label"])}'
            f' ({esc(s["model_label"])}) · {link(s["prompt_url"], "GitHub")}'
            f' · permalink: {esc(s["permalink"] or "none")}'
            f' · {link(COMPANION + "#" + s["sid"], "outputs in full")}'
            f' · {link("#t-" + s["sid"], "table row")}</div>')
    parts = [f'<div class="prompt" id="p-{s["sid"]}">', head]
    if s.get("cli"):
        for t, p in s["cli"]["prompts"]:
            parts.append(f'<div class="plabel">At {esc(t)} into the session:</div>{pre(p)}')
    elif s["prompt_text"]:
        if s.get("quotes_paraphrased"):
            parts.append(f'<div class="pnote para-note">{para_prompt_note(s, "Section 4.4")}</div>')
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
            if s["kept_in"] else "no commit named in the reply is in main, the manuscript branch or the JMI branch"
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
@page { size: Letter; margin: 0.85in 0.8in 0.8in 0.8in;
  @bottom-center { content: "Supplementary Materials 2, page " counter(page) " of " counter(pages);
                   font: 8pt 'Liberation Serif', serif; color: #555; } }
@page wide { size: Letter landscape; margin: 0.45in 0.45in 0.55in 0.45in;
  @bottom-center { content: "Supplementary Materials 2, page " counter(page) " of " counter(pages);
                   font: 8pt 'Liberation Serif', serif; color: #555; } }
html { font-family: 'Liberation Serif', 'DejaVu Serif', 'Noto Color Emoji', serif; font-size: 10.5pt;
       line-height: 1.38; color: #111; }
body { margin: 0; }
h1 { font-size: 16pt; line-height: 1.25; margin: 0 0 6pt; }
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


# ---------------------------------------------------------------- the technical discussion

DISC_COLS = [("records", "Posts by people in the record"), ("entries", "Entries in Part 2"),
             ("prompts", "of them prompts"), ("paraphrased", "of them paraphrased"),
             ("left_empty", "Left out: empty"), ("left_automatic", "Left out: automatic")]


def disc_tables(disc, dc):
    """Tables 6 to 8 of Section 4: counts, index of threads, paraphrased entries."""
    rows = ['<table class="counts" id="tab-disc-counts"><thead><tr><th>Kind of post</th>'
            + "".join(f"<th class=num>{esc(h)}</th>" for _, h in DISC_COLS) + "</tr></thead><tbody>"]
    tot = Counter()
    for k in D.KINDS:
        b = dc["by_kind"][k]
        tot.update(b)
        rows.append(f'<tr data-kind="{k}"><td>{esc(D.KIND_PLURAL[k])}</td>'
                    + "".join(f"<td class=num>{b.get(f, 0)}</td>" for f, _ in DISC_COLS) + "</tr>")
    rows.append('<tr data-kind="all"><td><b>All</b></td>'
                + "".join(f"<td class=num><b>{tot.get(f, 0)}</b></td>" for f, _ in DISC_COLS)
                + "</tr></tbody></table>")
    t6 = "".join(rows)

    rows = ['<table class="counts dindex"><colgroup><col style="width:38%"><col style="width:5.5%">'
            '<col style="width:8.5%"><col style="width:23%"><col style="width:9%"><col style="width:9%">'
            '<col style="width:7%"></colgroup><thead><tr><th>Thread</th><th>Kind</th>'
            '<th class=num>Entries (prompts)</th><th>People</th><th>First</th><th>Last</th>'
            '<th>Part 2</th></tr></thead><tbody>']
    for n, t in sorted(disc["threads"].items()):
        rows.append(
            f'<tr data-thread="{n}" data-entries="{len(t["entries"])}" data-prompts="{t["n_prompts"]}">'
            f'<td>{link(t["url"], "#" + str(n))} {esc(t["title"])}</td>'
            f'<td>{"PR" if t["kind"] == "pull_request" else "issue"}</td>'
            f'<td class=num>{len(t["entries"])} ({t["n_prompts"]})</td>'
            f'<td>{esc(", ".join(t["people"]))}</td><td class="date">{t["first"]}</td>'
            f'<td class="date">{t["last"]}</td><td>{link(COMPANION + "#T" + str(n), "T" + str(n))}</td></tr>')
    rows.append("</tbody></table>")
    t7 = "".join(rows)

    paras = sorted((e for e in disc["entries"].values() if e["mode"] == "paraphrase"),
                   key=lambda e: (S.item_time(e["item"]), e["item"]["id"]))
    rows = ['<table class="counts dpara"><colgroup><col style="width:8.5%"><col style="width:6%">'
            '<col style="width:11%"><col style="width:17%"><col style="width:46.5%"><col style="width:11%">'
            '</colgroup><thead><tr><th>Date</th><th>Thread</th><th>Posted by</th><th>Outside the team</th>'
            '<th>Paraphrase</th><th>Links</th></tr></thead><tbody>']
    for e in paras:
        r, p = e["item"], e["para"]
        rows.append(
            f'<tr data-id="{r["id"]}"><td class="date">{S.item_time(r)[:10]}</td>'
            f'<td>{link(disc["threads"][r["number"]]["url"], "#" + str(r["number"]))}</td>'
            f'<td>{esc(S.PERSON.get(r["user"]) or r["user"])}</td><td>{esc(p["outside_person"])}</td>'
            f'<td>{esc(p["paraphrase"])}' + (f' (Prompt, {esc(", ".join(e["prompt_sids"]))}.)' if e["prompt_sids"] else "")
            + f'</td><td>{link(S.item_url(r), short_gh(S.item_url(r)))}<br>'
            f'{link(COMPANION + "#D" + str(r["id"]), "Part 2")}</td></tr>')
    rows.append("</tbody></table>")
    t8 = "".join(rows)
    return t6, t7, t8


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
            g = ("zz-local", "Local command-line sessions")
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
    # the technical discussion: guide, rule and counts, index, paraphrased entries
    out.append(fill(texts["discussion"], values))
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


def entry_block(e):
    """One post by a person in Part 2: header, notes, then the text word for word
    (or, for feedback from outside the team, a paraphrase)."""
    r = e["item"]
    when = S.item_time(r).replace("T", " ").replace("Z", " UTC")
    kind = esc(D.KIND_LABEL[r["kind"]])
    if r["kind"] == "review_comment":
        kind += f' on <code>{esc(r.get("path") or "")}</code>'
    if r["kind"] == "review":
        kind += f' ({esc(D.REVIEW_STATE.get(r.get("state"), (r.get("state") or "").lower()))})'
    zen = "Zenodo: pending" if e["pending"] else f'Zenodo id {r["id"]}'
    url = S.item_url(r)
    head = (f'<h3><b>{esc(D.person_label(r["user"]))}</b> · {esc(when)} · {kind} · '
            f'<a class="gh" href="{esc(url, quote=True)}">GitHub</a> · {zen}</h3>')
    notes = []
    if e["prompt_sids"]:
        sids = e["prompt_sids"]
        notes.append(("Prompt, session " if len(sids) == 1 else "Prompt, sessions ")
                     + ", ".join(link("#" + x, x) for x in sids)
                     + ((" (Part 1 gives the prompt with the feedback it quotes paraphrased in the same "
                         "way, and the rest word for word)") if e["mode"] == "paraphrase" else ""))
    if e["tool_written"]:
        notes.append("the post says it was written by Claude Code")
    if e["edited"]:
        notes.append("edited after posting; this is the latest captured text")
    note = f'<div class="note">{"; ".join(notes)}.</div>' if notes else ""
    if e["mode"] == "paraphrase":
        p = e["para"]
        body = (f'<p class="para"><b>Paraphrase</b> of a post that reports feedback from outside the team '
                f'({esc(p["outside_person"])}): {esc(p["paraphrase"])} The full text is on GitHub, at the link '
                f'above.</p>')
    else:
        body = f"<pre>{esc(D.entry_text(r))}</pre>"
    return (f'<div class="entry {e["mode"]}" id="D{r["id"]}" data-kind="{r["kind"]}" '
            f'data-thread="{r["number"]}">{head}{note}{body}</div>')


def ai_line(x):
    r0 = x["items"][0]
    when = S.item_time(r0).replace("T", " ").replace("Z", " UTC")
    more = len(x["items"]) - 1
    return (f'<div class="ai">{esc(when)} · {esc(D.ai_label(r0))}'
            + (f" and {more} more post{'s' if more > 1 else ''} of the same session" if more else "")
            + f', session {link("#" + x["sid"], x["sid"])}: full text in Part 1</div>')


def build_companion(sessions, rec, values, texts, disc):
    out = ["<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
           f"<title>{esc(TITLE)}: companion file</title>"
           f"<style>{COMPANION_CSS}</style></head><body>"]
    out.append("<h1>Supplementary Materials 2, companion file: the AI prompts, posted outputs and "
               "technical discussion in full</h1>")
    out.append(fill(texts["companion_intro"], values))
    # ---- Part 1
    out.append('<h1 class="part" id="part1">Part 1. Prompts and posted outputs, by session</h1>')
    out.append(fill(texts["part1_intro"], values))
    for s in sessions:
        out.append(f'<section id="{s["sid"]}"><h2>{s["sid"]} · {esc(s["start"])} · '
                   f'{esc(s["tool_label"])} ({esc(s["model_label"])}) · '
                   f'{esc(s["requester"] or "requester not recorded")}</h2>')
        th = f'{S.thread_label(rec, s["thread"])}: {thread_title(rec, s["thread"])}' if s["thread"] else ""
        back = (f' · the thread in Part 2: {link("#T" + str(s["thread"]), "T" + str(s["thread"]))}'
                if s["thread"] in disc["threads"] else "")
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
                note = (f'<p class="para">{para_prompt_note(s, "Section 4.4 of the PDF")}</p>'
                        if s.get("quotes_paraphrased") else "")
                out.append(f"<h3>Prompt{' as archived' if s['prompt_first_text'] is not None else ''}"
                           f"{' (paraphrased in part)' if s.get('quotes_paraphrased') else ''}</h3>"
                           f"{note}<pre>{esc(s['prompt_text'])}</pre>")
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
    # ---- Part 2
    out.append('<h1 class="part" id="part2">Part 2. Technical discussion, by thread</h1>')
    out.append(fill(texts["part2_intro"], values))
    out.append('<section id="index"><h2>Threads</h2><table class="tidx"><thead><tr><th>Thread</th>'
               '<th>Entries (prompts)</th><th>People</th><th>First</th><th>Last</th></tr></thead><tbody>')
    for n, t in sorted(disc["threads"].items()):
        out.append(f'<tr><td>{link("#T" + str(n), ("PR" if t["kind"] == "pull_request" else "Issue") + " #" + str(n))}'
                   f': {esc(t["title"])}</td><td>{len(t["entries"])} ({t["n_prompts"]})</td>'
                   f'<td>{esc(", ".join(t["people"]))}</td><td class="nowrap">{t["first"]}</td>'
                   f'<td class="nowrap">{t["last"]}</td></tr>')
    out.append(f'</tbody></table><p class="meta">Posts by people left out: '
               f'{link("#left-out", "the list at the end of Part 2")}.</p></section>')
    for n, t in sorted(disc["threads"].items()):
        kind = "PR" if t["kind"] == "pull_request" else "Issue"
        out.append(f'<section id="T{n}" class="thread"><h2>{kind} #{n}: {esc(t["title"])}</h2>')
        out.append(f'<div class="meta">{link(t["url"], "the thread on GitHub")} · {len(t["entries"])} '
                   f'entr{"ies" if len(t["entries"]) != 1 else "y"} by people ({t["n_prompts"]} of them '
                   f'prompts{", " + str(t["n_para"]) + " paraphrased" if t["n_para"] else ""}) · '
                   f'{esc(", ".join(t["people"]))} · {t["first"]} to {t["last"]} · '
                   f'{link("#index", "list of threads")}</div>')
        for x in t["rows"]:
            out.append(entry_block(x["entry"]) if x["type"] == "entry" else ai_line(x))
        out.append("</section>")
    out.append('<section id="left-out"><h2>Posts by people left out</h2>')
    out.append(fill(texts["left_out_intro"], values))
    out.append('<table class="left"><thead><tr><th>Record</th><th>Thread</th><th>Posted by</th><th>Date (UTC)</th>'
               '<th>Kind</th><th>Reason</th></tr></thead><tbody>')
    for x in sorted(disc["left_out"], key=lambda x: (S.item_time(x["item"]), x["item"]["id"])):
        r = x["item"]
        out.append(f'<tr id="X{r["id"]}" data-kind="{r["kind"]}" data-reason="{x["code"]}">'
                   f'<td>{link(S.item_url(r), str(r["id"]))}</td>'
                   f'<td>{esc(S.thread_label(rec, r["number"]))}</td><td>{esc(D.person_label(r["user"]))}</td>'
                   f'<td class="nowrap">{esc(S.item_time(r)[:16].replace("T", " "))}</td>'
                   f'<td>{esc(D.KIND_LABEL[r["kind"]])}</td><td>{esc(x["code"])}: {esc(x["reason"])}</td></tr>')
    out.append("</tbody></table></section>")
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
                                os.path.join(ROOT, "copilot-session-429c438c-d1fb-4183-b5ec-c5483e2c4e38.md"),
                                session_commits=sc)
    paraphrase_prompts(sessions)
    derive(sessions, rec, commits)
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
                      f"{'am' if mt.hour < 12 else 'pm'} Mountain Standard Time)")
    else:
        fetch_time = ""
    values = {
        "archive_doi": S.ARCHIVE_DOI, "archive_concept_doi": S.ARCHIVE_CONCEPT_DOI,
        "archive_file": S.ARCHIVE_FILE, "build_date": build_date, "fetch_time": fetch_time,
        "n_sessions": c["n_sessions"], "output_mchars": f"{c['output_chars'] / 1e6:.1f}",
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
        "n_prompts_verbatim": sum(1 for s in sessions if s["prompt_text"] and not s.get("quotes_paraphrased")),
        "n_prompts_para": sum(1 for s in sessions if s.get("quotes_paraphrased")),
        "prompt_para_rows": ", ".join(link("#p-" + s["sid"], s["sid"]) for s in sessions
                                      if s.get("quotes_paraphrased")),
        "prompt_para_rows_plain": ", ".join(s["sid"] for s in sessions if s.get("quotes_paraphrased")),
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
    extra_path = os.path.join(HERE, "data", "extra-values.json")
    if os.path.exists(extra_path):
        values.update(json.load(open(extra_path)))

    texts = {}
    for name in ("front", "summary", "table_intro", "prompts_intro", "discussion", "outputs", "missing",
                 "companion_intro", "part1_intro", "part2_intro", "left_out_intro"):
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
    disc = D.build(rec, sessions)
    dc = D.counts(disc, rec)
    # outside feedback quoted in a prompt is paraphrased in Section 3 and Part 1 as well
    by_sid = {s["sid"]: s for s in sessions}
    unlisted = [e["item"]["id"] for e in disc["entries"].values() if e["mode"] == "paraphrase"
                and any(not by_sid[x].get("quotes_paraphrased") for x in e["prompt_sids"])]
    if unlisted:
        raise SystemExit(f"paraphrased entries given in full as prompts: {unlisted}; "
                         "list their quoted blocks in data/paraphrased-prompts.tsv")
    values.update({k: v for k, v in dc.items() if k != "by_kind"})
    values["table_disc_counts"], values["table_disc_index"], values["table_paraphrased"] = disc_tables(disc, dc)
    hp = os.path.join(HERE, "text", "history.html")
    values["history"] = fill(open(hp, encoding="utf-8").read(), values) if os.path.exists(hp) else ""
    figures(sessions, os.path.join(HERE, "figures"))
    os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
    with open(os.path.join(HERE, "build", "ai-history.html"), "w", encoding="utf-8") as fh:
        fh.write(build_main_html(sessions, rec, c, values, texts))
    with open(os.path.join(HERE, COMPANION), "w", encoding="utf-8") as fh:
        fh.write(build_companion(sessions, rec, values, texts, disc))

    with open(os.path.join(HERE, "data", "sessions.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "start_utc", "asked_by", "person", "tool", "access_route", "model",
                    "thread", "status", "request_first_words", "result_first_line", "what_came_of_it",
                    "commits", "kept_in", "next_comment_by_a_person", "next_comment_url", "pr_merged",
                    "github_link", "permalink", "notes"])
        for s in sessions:
            fu = s["followup"] or {}
            w.writerow([s["sid"], s["start"], s["requester"], s["person"], s["tool"], s["route"],
                        s["model_label"], s["thread"] or "", s["status"], s["request"], s["result"],
                        s["came_of_it"], " ".join(x[:7] for x in s["commits"]), "; ".join(s["kept_in"]),
                        (f'{fu.get("date")} {fu.get("user")}: ' + (f'next request {fu["next_sid"]}'
                         if fu.get("next_sid") else fu.get("text", ""))) if fu else "",
                        fu.get("url", ""), (s["merged"] or [""])[0], s["prompt_url"], s["permalink"],
                        "; ".join(s["notes"])])
    with open(os.path.join(HERE, "data", "prompts.jsonl"), "w", encoding="utf-8") as fh:
        for s in sessions:
            fh.write(json.dumps({
                "row": s["sid"], "key": s["key"],
                "items": [{"kind": it["kind"], "id": it["id"], "source": it.get("source", "")}
                          for it in s["prompt_items"]],
                "prompt": s["prompt_text"], "prompt_as_first_posted": s["prompt_first_text"],
                **({"quoted_feedback_paraphrased": s["quotes_paraphrased"]} if s.get("quotes_paraphrased") else {}),
                "outputs": [{"kind": o.get("kind"), "id": o.get("id")} for o in s["outputs"]],
                "work_events": [e["id"] for e in ([s["_work"]] if s.get("_work") else [])
                                + s.get("_child_work", [])],
            }, ensure_ascii=False) + "\n")
    with open(os.path.join(HERE, "data", "discussion.jsonl"), "w", encoding="utf-8") as fh:
        rows = [(e["item"], "entry", e["mode"], "", e) for e in disc["entries"].values()]
        rows += [(x["item"], "left out", x["code"], x["reason"], None) for x in disc["left_out"]]
        for r, st, code, why, e in sorted(rows, key=lambda x: (x[0]["number"], S.item_time(x[0]), x[0]["id"])):
            fh.write(json.dumps({
                "id": r["id"], "kind": r["kind"], "thread": r["number"], "user": r["user"],
                "person": S.PERSON.get(r["user"], ""), "time": S.item_time(r), "url": S.item_url(r),
                "permalink": permalink(r), "status": st, "mode": code, "reason": why,
                "prompt_rows": (e or {}).get("prompt_sids", []), "tool_written": bool((e or {}).get("tool_written")),
                "edited": bool((e or {}).get("edited")),
            }, ensure_ascii=False) + "\n")
    cj = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in c.items()
          if k not in ("by_month_tool", "by_person_tool", "by_model", "by_status")}
    cj["by_month_tool"] = {m: dict(v) for m, v in sorted(c["by_month_tool"].items())}
    cj["by_person_tool"] = {p: dict(v) for p, v in c["by_person_tool"].items()}
    cj["by_model"] = [[t, m, n] for (t, m), n in c["by_model"].most_common()]
    cj["by_status"] = [[t, st, n] for (t, st), n in c["by_status"].most_common()]
    cj["values"] = {k: v for k, v in values.items() if not k.startswith("table_")}
    cj["discussion_by_kind"] = dc["by_kind"]
    with open(os.path.join(HERE, "data", "counts.json"), "w", encoding="utf-8") as fh:
        json.dump(cj, fh, indent=1, ensure_ascii=False, sort_keys=True)
    print(f"{len(sessions)} sessions; outputs {c['output_chars']:,} characters; technical discussion: "
          f"{dc['n_disc_entries']} entries ({dc['n_disc_prompts']} prompts, {dc['n_disc_para']} paraphrased) "
          f"in {dc['n_disc_threads']} threads, {dc['n_disc_left']} left out")


if __name__ == "__main__":
    main()
