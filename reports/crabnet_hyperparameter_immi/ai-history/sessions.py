"""Turn the public records into one list of AI sessions.

A session is one request to an AI tool and what the tool posted in reply.
Everything here is read from records: the Zenodo conversation archive, the
items posted on GitHub after it (data/post-archive.jsonl), the commit list of
every branch (data/commits.tsv), the Edison task files and the one Copilot CLI
session export in the repository. Nothing is inferred about what a person
thought; where the record is silent the session says "not recorded".

Adapted from jmi/ai-history/sessions.py of vertical-cloud-lab/tensegrity-optimization
at bf2923f (see README.md). Changes for this repository: its constants and people,
the @claude-orc route (a run on BYU's cluster whose reply can come hours after the
request, once the operator approves the login), the note on requests drafted by a
local Claude Code session from Sterling's shorter prompt, the outputs withheld for
the suggested reviewers (PR #56), and the scope rule (in_scope below).
"""

import glob
import gzip
import json
import os
import re
from collections import defaultdict
from datetime import datetime, timedelta

from redact import apply_extra

REPO = "sparks-baird/matsci-opt-benchmarks"
GH = f"https://github.com/{REPO}"
ARCHIVE_DOI = "10.5281/zenodo.25361543"
ARCHIVE_CONCEPT_DOI = "10.5281/zenodo.25361542"
ARCHIVE_FILE = "conversations-2026.jsonl.gz"
CLAUDE_WORKFLOW_ADDED = "2026-09-25T17:37:22Z"   # PR #57 merged; first claude[bot] reply 2026-09-25

BOTS = {"claude[bot]", "Copilot", "copilot-swe-agent[bot]", "claude",
        "copilot-pull-request-reviewer[bot]", "github-actions[bot]",
        "github-project-automation[bot]", "dependabot[bot]", "coveralls"}

# People. Only the authors' accounts that appear in the record; names as in the
# manuscript's author list.
PERSON = {
    "sgbaird": "S. G. Baird", "XZaitzeff": "X. Zaitzeff", "jeet-parikh": "J. Parikh",
}

# The threads of the paper and its revision (see in_scope and README.md): the ones
# named in the request for this history, plus issue #55, the request behind PR #56.
SCOPE_THREADS = {50, 51, 53, 54, 55, 56, 60, 61, 73, 74, 75, 76}
# Local commits outside the paper's folders that belong to a thread in scope:
# d288857 is the commit of PR #76 (claude.yml change that let the revision runs
# on PR #54 run code).
SCOPE_EXTRA_COMMITS = {"d288857c7de36058fbc596457dd71f2d5632f58d": "PR #76"}
# Outputs whose text is withheld: the suggested reviewers' names and assessments
# (PR #56 and its Edison task). Each is replaced by WITHHELD_NOTE.
WITHHELD_ITEMS = {("pull_request", 4565991288), ("issue_comment", 4596304077)}
WITHHELD_EDISON = {"add4359b-3898-48c3-9366-8c7bf1746765"}
WITHHELD_NOTE = ("[Left out of this history: this output names and assesses the suggested reviewers "
                 "for the submission to the journal. The full text is on GitHub, at the link above.]")
LOCAL_RX = re.compile(r"<summary>(?:<sub>)?Written by Claude Code from Sterling's prompt(?:</sub>)?</summary>")

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def is_human(user):
    return bool(user) and user not in BOTS and not user.endswith("[bot]")


def ts(s):
    """Parse a GitHub or Edison timestamp to a naive UTC datetime."""
    if not s:
        return None
    s = s.replace(" ", "T").replace("+00:00", "Z")
    s = re.sub(r"\.\d+", "", s)
    if s.endswith("Z"):
        s = s[:-1]
    m = re.match(r"(.*T\d\d:\d\d:\d\d)([+-]\d\d:\d\d)$", s)
    if m:
        base = datetime.fromisoformat(m.group(1))
        sign = 1 if m.group(2)[0] == "+" else -1
        hh, mm = map(int, m.group(2)[1:].split(":"))
        return base - sign * timedelta(hours=hh, minutes=mm)
    return datetime.fromisoformat(s)


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ") if dt else ""


# ---------------------------------------------------------------- loading

def read_jsonl_gz(path):
    raw = gzip.open(path, "rb").read().decode("utf-8")
    # Split on "\n" only: some bodies hold U+2028, which splitlines() would cut.
    return [json.loads(line) for line in raw.split("\n") if line.strip()]


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    raw = open(path, encoding="utf-8").read()
    return [json.loads(line) for line in raw.split("\n") if line.strip()]


ITEM_KINDS = ("issue", "pull_request", "issue_comment", "review_comment", "review")


class Records:
    def __init__(self, archive_path, pending_path):
        self.archive_recs = read_jsonl_gz(archive_path)
        self.pending_recs = read_jsonl(pending_path)
        self.items = {}        # (kind, id) -> latest record
        self.snapshots = defaultdict(int)
        self.edits = defaultdict(list)   # node_id -> edit records
        self.events = {}
        self.redacted = []
        for r in self.archive_recs:
            r.setdefault("source", "archive")
            self._add(r)
        for r in self.pending_recs:
            key = (r["kind"], r.get("id"))
            if r["kind"] in ITEM_KINDS and key in self.items:
                continue  # the archive copy is the citable one
            self._add(r)
        self.threads = {}
        for (kind, _), r in self.items.items():
            if kind in ("issue", "pull_request"):
                self.threads[r["number"]] = r
        self.by_thread = defaultdict(list)
        for (kind, _), r in self.items.items():
            if kind in ("issue_comment", "review_comment", "review"):
                self.by_thread[r["number"]].append(r)
        for n in self.by_thread:
            self.by_thread[n].sort(key=lambda r: (item_time(r), r["id"]))
        self.events_by_thread = defaultdict(list)
        for e in self.events.values():
            self.events_by_thread[e.get("number")].append(e)
        for n in self.events_by_thread:
            self.events_by_thread[n].sort(key=lambda e: (e["created_at"], e["id"]))

    def _add(self, r):
        kind = r["kind"]
        for f in ("body", "title", "text"):
            if isinstance(r.get(f), str):
                red = apply_extra(r[f])
                if red != r[f]:
                    r[f] = red
                    self.redacted.append((kind, r.get("id") or r.get("node_id")))
        if kind in ITEM_KINDS:
            key = (kind, r["id"])
            self.snapshots[key] += 1
            old = self.items.get(key)
            if old is None or r["captured"] >= old["captured"]:
                self.items[key] = r
        elif kind == "edit":
            self.edits[r["node_id"]].append(r)
        elif kind == "event":
            old = self.events.get(r["id"])
            if old is None or r["captured"] >= old["captured"]:
                self.events[r["id"]] = r

    def revisions(self, item):
        """Edit records of an item, oldest first (the first is the text as posted)."""
        es = self.edits.get(item.get("node_id"), [])
        return sorted(es, key=lambda e: (e.get("edited_at") or "", e.get("captured") or ""))


def item_time(r):
    return r.get("created_at") or r.get("submitted_at") or ""


def item_url(r):
    url = r.get("url") or ""
    if r["kind"] == "review" and not url:
        url = f"{GH}/pull/{r['number']}#pullrequestreview-{r['id']}"
    return url


def item_text(r):
    if r["kind"] == "issue":
        return f"{r.get('title') or ''}\n\n{r.get('body') or ''}"
    return r.get("body") or ""


def thread_label(rec, n):
    t = rec.threads.get(n)
    if not t:
        return f"#{n}"
    kind = "PR" if t["kind"] == "pull_request" else "issue"
    return f"{kind} #{n}"


def thread_url(rec, n):
    t = rec.threads.get(n)
    if t and t.get("url"):
        return t["url"]
    return f"{GH}/issues/{n}"


# ---------------------------------------------------------------- commits

def load_commits(path):
    commits = {}
    with open(path, encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            row = dict(zip(header, line.rstrip("\n").split("\t")))
            commits[row["sha"]] = row
    return commits


MODEL_RX = re.compile(r"Claude (Opus|Fable|Sonnet|Haiku) ([0-9.]+)( \(1M context\))?")


def trailer_models(row):
    out = []
    for name in row.get("coauthor_names", "").split(";"):
        m = MODEL_RX.search(name)
        if m:
            out.append(f"Claude {m.group(1)} {m.group(2)}" + (" (1M)" if m.group(3) else ""))
    return out


SHA_RX = re.compile(r"(?<![0-9a-f])([0-9a-f]{7,40})(?![0-9a-f])")


def shas_in(text, commits, prefix_index):
    """Commit hashes named in a text that exist in the commit list."""
    found = []
    for m in SHA_RX.finditer(text or ""):
        h = m.group(1)
        if not re.search(r"[a-f]", h) or not re.search(r"[0-9]", h):
            continue
        full = prefix_index.get(h[:7])
        if full and full.startswith(h) and full not in found:
            found.append(full)
    return found


# ---------------------------------------------------------------- sessions

CLAUDE_RX = re.compile(r"@claude", re.I)
CLAUDE_PRINT_RX = re.compile(r"@claude-print", re.I)
CLAUDE_ORC_RX = re.compile(r"@claude-orc", re.I)
COPILOT_RX = re.compile(r"@copilot", re.I)
COPILOT_SEL_RX = re.compile(r"@copilot\+([A-Za-z0-9.\-]+)")
CLAUDE_SEL_RX = re.compile(r"@claude\+([A-Za-z0-9.\-]+)(?::(\w+))?")
CLAUDE_HEAD_RX = re.compile(r"^\*\*Claude (finished|encountered an error)[^*]*?@([\w\-\[\]]+)'s task")
RUN_RX = re.compile(r"actions/runs/(\d+)")
# The Action's own notice when it stops a run before Claude Code starts, because the pull
# request got a new commit between the request and the start of the run.
NOT_STARTED_RX = re.compile(r"PR #\d+ was updated after the trigger")


def strip_code(text):
    """Text without fenced code blocks and inline code spans."""
    t = re.sub(r"(?ms)^\s*(```|~~~).*?^\s*\1[^\n]*$", " ", text or "")
    return re.sub(r"(`+)(?:(?!\1).)+?\1", " ", t, flags=re.S)


def local_draft(text):
    """For a request drafted by a local Claude Code session from Sterling's shorter prompt:
    the footnote that says so, with the words it quotes. None for any other request."""
    m = LOCAL_RX.search(text or "")
    if not m:
        return None
    rest = text[m.end():]
    end = rest.find("</details>")
    body = rest[:end] if end >= 0 else rest
    return body.strip("\n")


def copilot_model(sel):
    s = sel.lower()
    m = re.match(r"claude-(opus|sonnet|haiku|fable)-([0-9.]+)", s)
    if m:
        return f"Claude {m.group(1).title()} {m.group(2)}"
    if s.startswith("mai-code-1-flash"):
        return "MAI Code 1 Flash"
    return sel


def new_session(**kw):
    s = dict(
        tool="", route="", model="not recorded", model_source="", requester="",
        thread=None, prompt_items=[], prompt_text="", prompt_first_text=None,
        outputs=[], run_ids=[], commits=[], status="", notes=[], pending=False,
        start="", key="",
    )
    s.update(kw)
    return s


def prompt_record(rec, item, text_override=None):
    """The exact prompt text from an item, with its first revision if edited."""
    revs = rec.revisions(item)
    final = text_override if text_override is not None else item_text(item)
    first = None
    if item["kind"] != "issue" and len(revs) > 1:
        t0 = revs[0].get("text")
        if t0 is not None and t0 != final:
            first = t0
    return final, first


def build_sessions(rec, commits, edison_dir, cli_export, session_commits=None):
    prefix_index = {}
    for sha in commits:
        prefix_index.setdefault(sha[:7], sha)
    sessions = []

    # ---- prompts in conversation items
    claude_triggers, copilot_triggers = [], []
    for (kind, _), it in rec.items.items():
        if kind not in ("issue", "issue_comment", "review_comment", "review"):
            continue
        if not is_human(it.get("user")):
            continue
        text = item_text(it)
        if kind == "issue":
            # the Claude workflow fires on issues opened with @claude in the title or body
            pass
        if CLAUDE_RX.search(text):
            if CLAUDE_PRINT_RX.search(text):
                claude_triggers.append((it, "print"))
            elif CLAUDE_ORC_RX.search(text):
                claude_triggers.append((it, "orc"))
            else:
                claude_triggers.append((it, "action"))
        # GitHub does not treat a name inside a code span or code block as a
        # mention, so "@copilot" written as code does not reach Copilot.
        if COPILOT_RX.search(strip_code(text)):
            copilot_triggers.append(it)

    # ---- Claude Code Action sessions
    csess = {}
    for it, route in claude_triggers:
        final, first = prompt_record(rec, it)
        s = new_session(
            tool="Claude Code", route={"print": "GitHub Action (@claude-print)",
                                       "orc": "GitHub Action (@claude-orc)"}.get(route, "GitHub Action (@claude)"),
            requester=it["user"], thread=it["number"], prompt_items=[it],
            prompt_text=final, prompt_first_text=first, start=item_time(it),
            key=f"{it['kind']}-{it['id']}", pending=it.get("source") == "github-pending",
        )
        m = CLAUDE_SEL_RX.search(final)
        if m:
            s["model"] = f"requested: {m.group(1)}" + (f" ({m.group(2)} effort)" if m.group(2) else "")
            s["model_source"] = "selector"
        if item_time(it) < CLAUDE_WORKFLOW_ADDED:
            s["notes"].append("posted before the Claude workflow was added (2026-09-25), so no run")
        d = local_draft(final)
        if d is not None:
            s["local_draft"] = d
        csess[s["key"]] = s
        sessions.append(s)

    by_thread_trig = defaultdict(list)
    for s in csess.values():
        by_thread_trig[s["thread"]].append(s)
    for n in by_thread_trig:
        by_thread_trig[n].sort(key=lambda s: s["start"])

    bot_items = [r for (k, _), r in rec.items.items()
                 if k == "issue_comment" and r.get("user") == "claude[bot]"]
    bot_items.sort(key=lambda r: (r["created_at"], r["id"]))
    orphans = []
    for b in bot_items:
        tb = ts(b["created_at"])
        m = CLAUDE_HEAD_RX.match((b.get("body") or "").strip())
        who = m.group(2) if m else None
        # An @claude-orc run starts only once the operator approves the cluster login,
        # which can be hours after the request; its reply may then come up to a day later.
        run = re.search(r"/actions/runs/(\d+)", b.get("body") or "")
        if run and run.group(1) in RUN_REQUEST:
            s = next(s for s in by_thread_trig.get(b["number"], [])
                     if any(it["id"] == RUN_REQUEST[run.group(1)] for it in s["prompt_items"]))
            s["outputs"].append(b)
            s["notes"].append(f"the run waited {(tb - ts(s['start'])).seconds // 3600} h "
                              f"{(tb - ts(s['start'])).seconds % 3600 // 60} min between the request "
                              f"and its reply; GitHub Actions records it as started 3 s after the request")
            continue
        cands = [s for s in by_thread_trig.get(b["number"], [])
                 if ts(s["start"]) <= tb + timedelta(seconds=5)
                 and (tb - ts(s["start"]) <= timedelta(minutes=90)
                      or ("orc" in s["route"] and not s["outputs"]
                          and tb - ts(s["start"]) <= timedelta(hours=24)))
                 and (who is None or who == s["requester"])]
        target = None
        for s in cands:                       # earliest unanswered trigger first
            if not s["outputs"]:
                target = s
                break
        if target is None and cands:          # a retry or a second reply
            target = cands[-1]
        if target is None and who is not None:
            # The reply names someone other than the request's author (for
            # example a run started by another person's action on the thread).
            near = [s for s in by_thread_trig.get(b["number"], [])
                    if ts(s["start"]) <= tb + timedelta(seconds=5)
                    and tb - ts(s["start"]) <= timedelta(minutes=10) and not s["outputs"]]
            if near:
                target = near[-1]
                target["notes"].append(
                    f"the reply names @{who}'s task, not the author of this request")
        if target is None:
            orphans.append(b)
            continue
        target["outputs"].append(b)

    for b in orphans:
        # A reply whose request is not an @claude item in the archive (for
        # example a run started by assigning an issue, or a request deleted later).
        s = new_session(
            tool="Claude Code", route="GitHub Action (@claude)", requester="",
            thread=b["number"], prompt_items=[], prompt_text="",
            start=b["created_at"], key=f"orphan-{b['id']}", outputs=[b],
            pending=b.get("source") == "github-pending",
        )
        m = CLAUDE_HEAD_RX.match((b.get("body") or "").strip())
        if m:
            s["requester"] = m.group(2)
        s["notes"].append("the request that started this run was not found in the record")
        sessions.append(s)

    # The workflow's own "Connected to ORC" comment (github-actions[bot]) opens each
    # @claude-orc run: it belongs to the run whose reply follows it.
    ga = [r for (k, _), r in rec.items.items() if k == "issue_comment"
          and r.get("user") == "github-actions[bot]" and (r.get("body") or "").startswith("Connected to ORC")]
    for g in sorted(ga, key=lambda r: (r["created_at"], r["id"])):
        tg = ts(g["created_at"])
        runs = [s for s in by_thread_trig.get(g["number"], []) if "orc" in s["route"]
                and ts(s["start"]) <= tg + timedelta(seconds=5)]
        after = [s for s in runs if s["outputs"] and timedelta(0) <= ts(s["outputs"][0]["created_at"]) - tg
                 <= timedelta(minutes=10)]
        target = after[-1] if after else (runs[-1] if runs else None)
        if target is not None:
            target["outputs"].insert(0, g)
        else:
            orphans.append(g)

    for s in sessions:
        if s["tool"] != "Claude Code":
            continue
        text = "\n".join(o.get("body") or "" for o in s["outputs"])
        s["run_ids"] = sorted(set(RUN_RX.findall(text[:600] if len(s["outputs"]) == 1 else text)))
        heads = [(o.get("body") or "").strip()[:200] for o in s["outputs"]
                 if o.get("user") != "github-actions[bot]"]
        if not heads:
            s["status"] = "no reply recorded"
        elif any(h.startswith("**Claude encountered an error") for h in heads) and not any(
                h.startswith("**Claude finished") for h in heads):
            s["status"] = "error"
        elif any(h.startswith("**Claude finished") for h in heads):
            s["status"] = "finished"
        elif any("Claude Code is working" in h for h in heads) or all(
                "github/user-attachments/assets/5ac382c7" in h or "5ac382c7-e004-429b-8e35-7feb3e8f9c6f" in h
                for h in heads):
            # the spinner image marks a progress comment that was never finished, unless
            # the comment was still being updated within two hours of the fetch
            last = max((o for o in s["outputs"] if o.get("user") != "github-actions[bot]"),
                       key=lambda o: o.get("updated_at") or o["created_at"])
            live = (last.get("source") == "github-pending" and last.get("captured")
                    and ts(last["captured"]) - ts(last.get("updated_at") or last["created_at"])
                    <= timedelta(hours=2))
            s["status"] = "in progress when fetched" if live else "stopped without a final reply"
        else:
            s["status"] = "reply posted"
        if heads and all(NOT_STARTED_RX.match(h) for h in heads):
            # the request's selector names the model asked for; no model ran
            s["model"], s["model_source"] = "not recorded", ""
            s["notes"].append("the Action stopped this run before Claude Code started, because the "
                              "pull request was updated after the request; the reply is the Action's "
                              "notice, and no model ran")

    # ---- Copilot coding agent sessions
    cop_sessions = []
    for it in copilot_triggers:
        final, first = prompt_record(rec, it)
        s = new_session(
            tool="GitHub Copilot", route="coding agent (@copilot)", requester=it["user"],
            thread=it["number"], prompt_items=[it], prompt_text=final,
            prompt_first_text=first, start=item_time(it),
            key=f"{it['kind']}-{it['id']}", pending=it.get("source") == "github-pending",
        )
        if it["kind"] == "review":
            extra = [c for (k, _), c in rec.items.items()
                     if k == "review_comment" and c.get("review_id") == it["id"]]
            extra.sort(key=lambda c: (c["created_at"], c["id"]))
            s["prompt_items"] += extra
        m = COPILOT_SEL_RX.search(final)
        if m:
            s["model"] = copilot_model(m.group(1))
            s["model_source"] = "selector"
        cop_sessions.append(s)
    sessions.extend(cop_sessions)
    cop_by_thread = defaultdict(list)
    for s in cop_sessions:
        cop_by_thread[s["thread"]].append(s)
    for n in cop_by_thread:
        cop_by_thread[n].sort(key=lambda s: s["start"])

    def norm(t):
        return re.sub(r"\s+", " ", (t or "")).strip().lower()

    def leading_quote(body):
        q = []
        for ln in (body or "").lstrip().split("\n"):
            if ln.startswith(">"):
                q.append(ln[1:].strip())
            else:
                break
        return " ".join(q)

    # work sessions from the timeline
    work = [e for e in rec.events.values() if e["event"] == "copilot_work_started"]
    work.sort(key=lambda e: (e["created_at"], e["id"]))
    finished = [e for e in rec.events.values()
                if e["event"] in ("copilot_work_finished", "copilot_work_finished_failure")]
    for e in work:
        e["_finish"] = None
        for f in sorted(finished, key=lambda f: f["created_at"]):
            if f.get("number") == e.get("number") and f["created_at"] >= e["created_at"]:
                e["_finish"] = f
                break
    # ---- Copilot code review
    reviews = [r for (k, _), r in rec.items.items()
               if k == "review" and r.get("user") == "copilot-pull-request-reviewer[bot]"]
    for rv in sorted(reviews, key=lambda r: r["submitted_at"]):
        n = rv["number"]
        req = [e for e in rec.events_by_thread.get(n, [])
               if e["event"] == "review_requested" and e.get("requested_reviewer") == "Copilot"
               and e["created_at"] <= rv["submitted_at"]]
        comments = [c for (k, _), c in rec.items.items()
                    if k == "review_comment" and c.get("review_id") == rv["id"]]
        comments.sort(key=lambda c: (c["created_at"], c["id"]))
        s = new_session(
            tool="GitHub Copilot", route="code review", thread=n,
            requester=req[-1]["actor"] if req else "",
            start=req[-1]["created_at"] if req else rv["submitted_at"],
            key=f"review-{rv['id']}", outputs=[rv] + comments, status="review posted",
        )
        s["prompt_text"] = ""
        # the timeline's copilot_work_started event for this review, if any
        t_req = ts(s["start"])
        for e in work:
            te = ts(e["created_at"])
            if (e.get("number") == n and not e.get("_review")
                    and timedelta(seconds=-10) <= te - t_req <= timedelta(minutes=5)
                    and te <= ts(rv["submitted_at"])):
                e["_review"] = rv["id"]
                s["_work"] = e
                break
        s["notes"].append("started by a review request; there is no prompt text"
                          if req else "no review request found; there is no prompt text")
        sessions.append(s)

    unmatched_work = []
    for e in work:
        if e.get("_review"):
            continue
        te = ts(e["created_at"])
        cands = [s for s in cop_by_thread.get(e.get("number"), [])
                 if ts(s["start"]) <= te + timedelta(seconds=5)
                 and te - ts(s["start"]) <= timedelta(minutes=30)
                 and not s.get("_work")]
        if cands:
            cands[-1]["_work"] = e
        else:
            unmatched_work.append(e)

    # Copilot replies (issue comments and review-thread replies)
    cop_comments = [r for (k, _), r in rec.items.items()
                    if k in ("issue_comment", "review_comment") and r.get("user") == "Copilot"
                    and not (k == "review_comment" and r.get("in_reply_to") is None)]
    cop_comments.sort(key=lambda r: (r["created_at"], r["id"]))
    new_pr_links = []
    stray = []
    for c in cop_comments:
        tc = ts(c["created_at"])
        cands = [s for s in cop_by_thread.get(c["number"], []) if ts(s["start"]) <= tc]
        target = None
        if c["kind"] == "review_comment":
            parent = rec.items.get(("review_comment", c.get("in_reply_to")))
            for s in reversed(cands):
                ids = {p["id"] for p in s["prompt_items"]}
                if parent and (parent["id"] in ids or parent.get("review_id") in ids):
                    target = s
                    break
        if target is None:
            q = norm(leading_quote(c.get("body")))
            q = re.sub(r"(\.\.\.|…)$", "", q).strip()
            if q:
                for s in reversed(cands):
                    p = norm(s["prompt_text"])
                    if p.startswith(q[:60]) or q[:60] in p:
                        target = s
                        break
        if target is None and cands:
            last = cands[-1]
            if tc - ts(last["start"]) <= timedelta(hours=6):
                target = last
        m = re.search(r"opened a new pull request, #(\d+)", c.get("body") or "")
        if target is not None:
            target["outputs"].append(c)
            if m:
                new_pr_links.append((target, int(m.group(1))))
        else:
            stray.append(c)

    # work sessions on new pull requests: find their request
    first_work_on = {}
    for e in work:
        first_work_on.setdefault(e.get("number"), e)
    linked_new = {n: s for s, n in new_pr_links}
    assigned = [e for e in rec.events.values()
                if e["event"] == "assigned" and e.get("assignee") == "Copilot"]
    for e in unmatched_work:
        n = e.get("number")
        thread = rec.threads.get(n)
        s = new_session(
            tool="GitHub Copilot", route="coding agent", requester=e.get("actor") or "",
            thread=n, start=e["created_at"], key=f"work-{e['id']}",
            pending=e.get("source") == "github-pending",
        )
        s["_work"] = e
        te = ts(e["created_at"])
        before = [r for r in rec.by_thread.get(n, [])
                  if is_human(r.get("user")) and r["kind"] in ("review", "review_comment", "issue_comment")
                  and timedelta(0) <= te - ts(item_time(r)) <= timedelta(minutes=3)]
        if before and not (first_work_on.get(n) is e and n in linked_new):
            src = before[-1]
            if src["kind"] == "review_comment" and src.get("review_id"):
                rv = rec.items.get(("review", src["review_id"]))
                if rv and timedelta(0) <= te - ts(item_time(rv)) <= timedelta(minutes=3):
                    src = rv
            items = [src]
            if src["kind"] == "review":
                extra = [c for (k, _), c in rec.items.items()
                         if k == "review_comment" and c.get("review_id") == src["id"]]
                items += sorted(extra, key=lambda c: (c["created_at"], c["id"]))
            final, first = prompt_record(rec, src)
            s["prompt_items"] = items
            s["prompt_text"] = final
            s["prompt_first_text"] = first
            secs = int((te - ts(item_time(src))).total_seconds())
            s["notes"].append(
                f"request matched by time: the work session started {secs} s after this "
                f"{src['kind'].replace('_', ' ')}, which does not mention @copilot")
            sessions.append(s)
            continue
        if first_work_on.get(n) is e and n in linked_new:
            parent = linked_new[n]
            parent.setdefault("_child_work", []).append(e)
            continue
        if first_work_on.get(n) is e and thread and thread.get("user") == "Copilot":
            body = thread.get("body") or ""
            mo = re.search(r"<summary>Original prompt</summary>\s*([\s\S]*?)</details>", body)
            src = None
            tp = ts(thread["created_at"])
            for a in sorted(assigned, key=lambda a: a["created_at"]):
                ta = ts(a["created_at"])
                iss = rec.threads.get(a.get("number"))
                if (iss and iss["kind"] == "issue" and timedelta(minutes=-1) <= tp - ta
                        <= timedelta(minutes=15)):
                    src = iss
            if src is not None:
                final, first = prompt_record(rec, src)
                s["prompt_items"] = [src]
                s["prompt_text"] = final
                s["notes"].append(
                    f"request: issue #{src['number']}, assigned to Copilot just before it opened "
                    f"PR #{n}")
            elif mo:
                s["prompt_text"] = mo.group(1).strip()
                s["prompt_items"] = [thread]
                s["notes"].append(f"request: the 'Original prompt' section of PR #{n}'s description")
            else:
                s["notes"].append("the request that started this work session was not found")
        else:
            s["notes"].append("the request that started this work session was not found")
        sessions.append(s)

    # outputs of the work sessions without a matched reply: Copilot comments in the window
    for s in sessions:
        if s["tool"] != "GitHub Copilot":
            continue
        e = s.get("_work")
        if e and s["route"] == "code review":
            s["work_started"] = e["created_at"]
            continue
        if e:
            s["work_started"] = e["created_at"]
            f = e.get("_finish")
            s["work_finished"] = f["created_at"] if f else ""
            s["status"] = ("finished" if f and f["event"] == "copilot_work_finished"
                           else "failed" if f else "no finish event")
        else:
            s["status"] = "reply posted" if s["outputs"] else "no work session or reply recorded"
        if s.get("_child_work"):
            s["notes"].append("Copilot opened a new pull request for this request: PR #"
                              + ", #".join(str(c.get("number")) for c in s["_child_work"]))
    for c in stray:
        thread_sessions = [s for s in sessions if s["tool"] == "GitHub Copilot"
                           and s["thread"] == c["number"] and s.get("_work")
                           and ts(s["start"]) <= ts(c["created_at"])]
        if thread_sessions:
            thread_sessions[-1]["outputs"].append(c)
        else:
            s = new_session(tool="GitHub Copilot", route="coding agent", thread=c["number"],
                            start=c["created_at"], key=f"orphan-{c['id']}", outputs=[c],
                            status="reply posted")
            s["notes"].append("the request this reply answers was not found in the record")
            sessions.append(s)

    # ---- Edison tasks
    commit_sessions = defaultdict(list)
    for key, shas in (session_commits or {}).items():
        for sha in shas:
            commit_sessions[sha].append(key)
    sessions.extend(edison_sessions(edison_dir, commits, commit_sessions))

    # ---- the Copilot CLI session export
    if cli_export and os.path.exists(cli_export):
        sessions.append(copilot_cli_session(cli_export))

    # ---- local command-line sessions that left only commits
    sessions.extend(local_commit_sessions(commits))

    # ---- pull requests opened by a session: their description is an output
    pr_items = [r for (k, _), r in rec.items.items()
                if k == "pull_request" and r.get("user") in ("claude[bot]", "Copilot")]
    first_work = {}
    for e in work:
        first_work.setdefault(e.get("number"), e)
    for pr in sorted(pr_items, key=lambda r: r["created_at"]):
        n = pr["number"]
        target = None
        if pr["user"] == "Copilot":
            e = first_work.get(n)
            for s in sessions:
                if e is not None and (s.get("_work") is e or e in s.get("_child_work", [])):
                    target = s
                    break
        else:
            tp = ts(pr["created_at"])
            cands = []
            for s in sessions:
                if s["tool"] != "Claude Code" or not s["outputs"] or not s["start"]:
                    continue
                ends = [ts(o.get("updated_at") or o.get("created_at")) for o in s["outputs"]]
                if ts(s["start"]) <= tp <= max(ends) + timedelta(minutes=2):
                    cands.append(s)
            named = [s for s in cands if any(
                re.search(rf"(?:/pull/{n}\b|#{n}\b)", o.get("body") or "") for o in s["outputs"])]
            target = (named or (cands if len(cands) == 1 else [None]))[-1]
        if target is not None and pr not in target["outputs"]:
            target["outputs"].append(pr)
            target["notes"].append(f"opened PR #{n}; its description (as archived) is an output")

    # ---- commits and models named in the outputs, else found on the run's branch
    session_commits = session_commits or {}
    bot_of = {"Claude Code": "claude[bot]", "GitHub Copilot": "copilot-swe-agent[bot]"}
    for s in sessions:
        text = "\n".join((o.get("body") or "") for o in s["outputs"])
        if not s["commits"] and s["tool"] in bot_of and s["start"]:
            # Only commits the session itself made: the tool's bot account, during
            # the session. A reply also cites older commits, which are not its own.
            times = [ts(s["start"])]
            for o in s["outputs"]:
                f = o.get("created_at") if o.get("kind") == "pull_request" else (
                    o.get("updated_at") or o.get("created_at") or o.get("submitted_at"))
                if f and re.match(r"\d{4}-\d\d-\d\dT", f):
                    times.append(ts(f))
            if s.get("work_finished"):
                times.append(ts(s["work_finished"]))
            lo, hi = ts(s["start"]) - timedelta(minutes=1), max(times) + timedelta(minutes=2)
            s["commits"] = [c for c in shas_in(text, commits, prefix_index)
                            if commits[c]["author"] == bot_of[s["tool"]]
                            and lo <= ts(commits[c]["author_date"]) <= hi]
        if not s["commits"] and session_commits.get(s["key"]):
            s["commits"] = [c for c in session_commits[s["key"]] if c in commits]
            if s["commits"]:
                s["commits_source"] = "branch"
                s["notes"].append("the reply names no commit; the commits listed are the ones its "
                                  "bot account pushed to the session's branch during the session")
        if s["tool"] == "Claude Code" and s["commits"]:
            models = []
            for sha in s["commits"]:
                for m in trailer_models(commits[sha]):
                    if m not in models:
                        models.append(m)
            if models:
                s["model"] = ", ".join(models)
                s["model_source"] = "commit trailer"
        # A run without commits names no model in a trailer: take it from the run's log.
        if s["tool"] == "Claude Code" and s["model_source"] != "commit trailer":
            # a progress comment links its run in its last line ("View job run")
            for rid in s["run_ids"] or re.findall(r"\[View job run\]\([^)]*/actions/runs/(\d+)\)", text):
                if rid in RUN_MODEL:
                    s["model"], model_id = RUN_MODEL[rid]
                    s["model_source"] = "run log"
                    s["notes"].append(f"no commit trailer of this session names a model; the model is "
                                      f"from the run's log (model `{model_id}`)")
                    break

    # ---- outputs withheld (the suggested reviewers, PR #56)
    for s in sessions:
        new = []
        for o in s["outputs"]:
            if (o.get("kind"), o.get("id")) in WITHHELD_ITEMS:
                o = dict(o, body=WITHHELD_NOTE, withheld=True)
                if "the names and assessments of the suggested reviewers are left out" not in " ".join(s["notes"]):
                    s["notes"].append("the names and assessments of the suggested reviewers are left out")
            new.append(o)
        s["outputs"] = new

    # ---- scope: only the sessions behind the paper and its revision (README.md)
    for s in sessions:
        s["in_scope"] = in_scope(s, commits)

    # ---- order and number
    sessions.sort(key=lambda s: (s["start"], s["key"]))
    out_of_scope = [s for s in sessions if not s["in_scope"]]
    sessions[:] = [s for s in sessions if s["in_scope"]]
    for i, s in enumerate(sessions, 1):
        s["sid"] = f"S{i:03d}"
    OUT_OF_SCOPE[:] = out_of_scope

    # ---- the session whose commit first added an Edison task's files
    owner = defaultdict(set)
    for s in sessions:
        if s["tool"] in ("Claude Code", "GitHub Copilot"):
            for sha in s["commits"]:
                owner[sha].add(s["key"])
    for key, shas in session_commits.items():
        for sha in shas:
            owner[sha].add(key)
    by_key = {s["key"]: s for s in sessions}
    for s in sessions:
        e = s.get("edison")
        if not e or not e["first_commit"]:
            continue
        keys = sorted(k for k in owner.get(e["first_commit"], ()) if k in by_key)
        if not keys:
            continue
        parent = min((by_key[k] for k in keys), key=lambda x: x["start"])
        e["committed_by_sid"] = parent["sid"]
        # The session submitted the task only if the task's own time falls inside it.
        inside = False
        if e.get("own_time") and parent["start"]:
            t0 = ts(parent["start"])
            times = [t0]
            for o in parent["outputs"]:
                f = o.get("updated_at") or o.get("created_at") or o.get("submitted_at")
                if f and re.match(r"\d{4}-\d\d-\d\dT", f):
                    times.append(ts(f))
            for sha in parent["commits"]:
                if sha in commits:
                    times.append(ts(commits[sha]["author_date"]))
            inside = t0 - timedelta(minutes=5) <= ts(s["start"]) <= max(times) + timedelta(minutes=30)
        if inside:
            e["parent_sid"] = parent["sid"]
            s["requester"] = parent["requester"]
            s["notes"].append(f"submitted during the session in row {parent['sid']}, whose commit "
                              f"{e['first_commit'][:7]} first added the task files; "
                              f"'who asked' is that session's requester")
        else:
            s["notes"].append(f"the task files were first committed by the session in row "
                              f"{parent['sid']} (commit {e['first_commit'][:7]}); the task's own "
                              f"time is not inside that session, so who submitted it is not recorded")
    return sessions


OUT_OF_SCOPE = []   # sessions in the record that are not in scope, filled by build_sessions

# A run whose reply came hours after its request, matched by the GitHub Actions record of
# the run (run 52821975096 was created at 2026-12-30T19:19:02Z, 3 s after the request, and
# posted its reply at 23:07:57): run id -> id of the request comment.
RUN_REQUEST = {"52821975096": 8231948194}

# The model of runs whose commits (if any) name none in a trailer, from the run's log on
# GitHub Actions: workflow run id -> (model, model id in the log). Runs 53296806960 and
# 53296809523 are the two audits of 2027-01-02, which made no commits (the string
# claude-fable-5-2 is in both logs, read with `gh run view <id> --log` on 2027-01-02);
# run 53299979993 was still running at the cutoff of an earlier build (its commits now
# name the model); run 53306454038 is the session that built this version, still running
# at the cutoff.
RUN_MODEL = {
    "53296806960": ("Claude Fable 5.2", "claude-fable-5-2"),
    "53296809523": ("Claude Fable 5.2", "claude-fable-5-2"),
    "53299979993": ("Claude Fable 5.2", "claude-fable-5-2"),
    "53306454038": ("Claude Fable 5.2", "claude-fable-5-2"),
}


def in_scope(s, commits):
    """A session is in scope if it started on one of SCOPE_THREADS, if it is an Edison
    task whose files are in the paper's folders, or if it is a local session whose
    commits change the paper's files (or are listed in SCOPE_EXTRA_COMMITS)."""
    if s["tool"] == "Edison Scientific":
        return any(f.startswith("reports/crabnet_hyperparameter") for f in s["edison"]["files"])
    if s["status"] == "commits only":
        return bool(s["commits"])     # local_commit_sessions keeps only the commits in scope
    return s["thread"] in SCOPE_THREADS


def edison_sessions(tasks_path, commits=None, commit_sessions=None):
    """One session per Edison task in data/edison-tasks.jsonl (export_edison.py).

    The query and the answer are the task files' text, after the same redaction as the
    conversation records. commit_sessions maps a commit to the sessions it belongs to, so
    that the session whose commit first added the task files can be named.
    """
    from redact import redact
    commits = commits or {}
    commit_sessions = commit_sessions or {}
    out = []
    if not tasks_path or not os.path.exists(tasks_path):
        return out
    for line in open(tasks_path, encoding="utf-8"):
        t = json.loads(line)
        tid = t["task_id"]
        clean = lambda x: apply_extra(redact(x)) if x else ""
        query, answer = clean(t["query"]), clean(t["answer"])
        notes = []
        start = ""
        created = (t.get("created_at") or "").strip()
        if created:
            try:
                start = iso(ts(created if "T" in created or " " in created
                               else created + "T00:00:00+00:00"))
                if not re.search(r"\d:\d", created):
                    notes.append("the task files give the submission date only")
            except ValueError:
                start = ""
        own_time = bool(start)
        if not start and t.get("first_commit_date"):
            start = iso(ts(t["first_commit_date"]))
            notes.append("no submission time in the task files; the date is that of the "
                         "commit that first added them")
        files = t.get("files") or []
        by_path = {f["path"]: f for f in files}

        def link(path):
            f = by_path.get(path.replace(" (markdown record)", ""))
            if not f or not f.get("commit"):
                return ""
            return f"{GH}/blob/{f['commit'][:7]}/{f['path']}"

        q_src = t.get("query_source") or ""
        a_src = t.get("answer_source") or ""
        first = t.get("first_commit") or ""
        parent = sorted(commit_sessions.get(first, []))
        s = new_session(
            tool="Edison Scientific", route=t.get("job") or "job not recorded",
            model=t.get("job") or "not recorded", model_source="job name", start=start,
            key=f"edison-{tid}", prompt_text=query,
            status=t.get("status") or ("answer in the task files (no status recorded)" if answer or tid in WITHHELD_EDISON
                                       else "submitted (no result file)"),
        )
        s["edison"] = {
            "task_id": tid, "files": [f["path"] for f in files], "answer_file": a_src,
            "query_file": q_src, "summary": t.get("summary") or "",
            "query_url": link(q_src) if q_src else "", "answer_url": link(a_src) if a_src else "",
            "first_commit": first, "first_commit_date": t.get("first_commit_date") or "",
            "first_commit_author": (commits.get(first) or {}).get("author", ""),
            "branch": next((f["branch"] for f in files if f.get("commit") == first), ""),
            "parent_keys": parent, "own_time": own_time,
        }
        if tid in WITHHELD_EDISON:
            notes.append("the task file holds the question and the answer; the answer names and "
                         "assesses the suggested reviewers and is left out")
            s["outputs"] = [{"kind": "edison_answer", "id": tid, "body": WITHHELD_NOTE,
                             "created_at": start, "url": link(q_src), "user": "Edison",
                             "withheld": True}]
        elif answer:
            s["outputs"] = [{"kind": "edison_answer", "id": tid, "body": answer,
                             "created_at": start, "url": s["edison"]["answer_url"],
                             "user": "Edison"}]
        if not query:
            notes.append("the query text is not in the task files")
        elif q_src.endswith("(markdown record)"):
            notes.append("query taken from the Question: line of the Markdown record")
        if first:
            who = s["edison"]["first_commit_author"]
            notes.append(f"task files first added by commit {first[:7]}"
                         + (f" ({who})" if who else "")
                         + (f" on branch {s['edison']['branch']}" if s["edison"]["branch"] else ""))
        s["notes"].extend(notes)
        out.append(s)
    return out


def copilot_cli_session(path):
    text = apply_extra(open(path, encoding="utf-8").read())
    blocks = re.split(r"\n---\n", text)
    prompts, replies = [], []
    for b in blocks:
        m = re.search(r"<sub>⏱️ ([^<]+)</sub>\s*\n\s*### (👤 User|💬 Copilot)\s*\n([\s\S]*)$", b)
        if not m:
            continue
        body = m.group(3).strip("\n")
        if m.group(2) == "👤 User":
            prompts.append((m.group(1), body.strip()))
        else:
            replies.append((m.group(1), body.strip()))
    start = re.search(r"\*\*Started:\*\* ([^\n]+?)\s*$", text, re.M)
    s = new_session(
        tool="GitHub Copilot", route="command-line interface (session export)",
        requester="sgbaird", start="2026-06-09T00:00:00Z", key="copilot-cli-429c438c",
        prompt_text="\n\n".join(f"[{t}] {p}" for t, p in prompts), status="session export",
    )
    s["cli"] = {"file": os.path.basename(path), "prompts": prompts, "replies": replies,
                "started_local": start.group(1) if start else ""}
    s["outputs"] = [{"kind": "cli_reply", "id": f"cli-{i}", "body": body,
                     "created_at": "2026-06-09", "user": "Copilot CLI",
                     "url": f"{GH}/blob/4647c2c/{os.path.basename(path)}", "offset": t}
                    for i, (t, body) in enumerate(replies, 1)]
    s["notes"].append("the only full session log in the repository; committed by S. G. Baird "
                      "in 4647c2c ('github copilot cli session with Marcus')")
    return s


LOCAL_OUT = []   # local AI commits outside the scope, for the count in README.md
# The local Claude Code session of 2026-12-29 to 2027-01-02 (the one that drafted requests,
# Section S-12 of Part 1) is one session: its commits form one row, whatever their day.
LOCAL_SESSION = ("2026-12-29", "2027-01-02")


def local_commit_sessions(commits):
    """Commits made in local sessions (a person's commit with an AI trailer), grouped by day."""
    groups = defaultdict(list)
    for sha, c in commits.items():
        if c["author"] in ("claude[bot]", "copilot-swe-agent[bot]"):
            continue
        names = c.get("coauthor_names", "")
        if "Copilot Autofix" in names:
            tool, route = "GitHub Copilot", "Autofix (code scanning)"
        elif re.search(r"(^|;)Copilot($|;)", names):
            tool, route = "GitHub Copilot", "command-line interface (commits only)"
        elif MODEL_RX.search(names):
            tool, route = "Claude Code", "command-line interface (commits only)"
        else:
            continue
        if not (int(c.get("paper_files") or 0) > 0 or sha in SCOPE_EXTRA_COMMITS):
            LOCAL_OUT.append(c)
            continue
        day = c["author_date"][:10]
        key = (tool, route, c["author"], day)
        if tool == "Claude Code" and LOCAL_SESSION[0] <= day <= LOCAL_SESSION[1]:
            key = (tool, route) + LOCAL_SESSION     # one session, whatever the day of the commit
        groups[key].append(c)
    out = []
    for (tool, route, author, day), cs in sorted(groups.items(), key=lambda kv: kv[0][3]):
        cs.sort(key=lambda c: c["author_date"])
        one = (author, day) == LOCAL_SESSION
        if one:
            author, day = cs[0]["author"], cs[0]["author_date"][:10]   # dated by its first commit
        models = []
        for c in cs:
            for m in trailer_models(c):
                if m not in models:
                    models.append(m)
        s = new_session(
            tool=tool, route=route, requester=author, start=f"{day}T00:00:00Z",
            key=f"local-{tool}-{day}-{author}", commits=[c["sha"] for c in cs],
            model=", ".join(models) if models else "not recorded",
            model_source="commit trailer" if models else "", status="commits only",
        )
        s["notes"].append("a local session: the prompts were not recorded, only the commits; "
                          + ("its commits of " + " and ".join(sorted({c["author_date"][:10] for c in cs}))
                             + " are in this one row, because they are from the local session of "
                             "2026-12-29 to 2027-01-02, which the authors count as one session "
                             "(Section S-12 of Part 1)" if one and len({c["author_date"][:10] for c in cs}) > 1
                             else "commits are grouped by day because the record does not show where "
                             "one session ends and the next begins"))
        out.append(s)
    return out
