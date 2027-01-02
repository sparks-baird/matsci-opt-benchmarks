"""Collect the Edison tasks recorded on any branch of the repository.

Adapted from jmi/ai-history/export_edison.py of vertical-cloud-lab/tensegrity-optimization
at bf2923f (see README.md).

Usage:
    python -I export_edison.py MIRROR OUT.jsonl

MIRROR is a clone of the repository with every branch fetched (export_commits.sh
makes one). On each branch the script lists the files whose path names Edison
("edison", "futurehouse" or "paperqa"), reads the JSON, Markdown and text ones,
and groups them by Edison task id. It writes one JSON line per task:

    task_id, job, created_at, created_source, status, summary,
    query, query_source, answer, answer_source,
    files: [{path, branch, blob, commit, commit_date}], first_commit, first_commit_date

The query and the answer are copied exactly as the files hold them, after the same
redaction as the conversation records (redact.py and redactions.tsv). A query comes
from a task file's "query" (or "task" or "question") field; failing that from a file
named like query.md or review_prompt.md beside the task; failing that from the
"Question:" line of a Markdown record (marked query_source "markdown record").
The answer comes from "formatted_answer" or "answer" (or, in a full trajectory, the
answer in its final environment frame); failing that from a Markdown file named with
the task id. "commit" is the first commit, on the branch where the
file was found, that added the file.
"""
import collections
import json
import os
import re
import subprocess
import sys

UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
PREFIX = re.compile(r"(?<![0-9a-f])[0-9a-f]{8}(?![0-9a-f])")
EDISON_PATH = re.compile(r"edison|futurehouse|paperqa", re.I)
SKIP_PATH = re.compile(r"memory|trajectory-files|artifacts\.json|\.ipynb$", re.I)
QUERY_NAME = re.compile(r"(^|[-_/])(query|prompt|question|review_prompt)[^/]*\.(md|txt)$", re.I)


# Tasks whose answer is left out of this history, with the reason.
WITHHELD = {"add4359b-3898-48c3-9366-8c7bf1746765":
            "the answer names and assesses the suggested reviewers for the submission"}


def git(mirror, *args):
    return subprocess.run(["git", "-C", mirror, *args], capture_output=True, text=True,
                          check=True).stdout


# Branches named first are preferred when a file is on several; the branch this history
# is built on is skipped, since everything on it comes from the revision branch (PR #54).
PREFERRED = ["origin/main", "origin/copilot/rework-crabnet-benchmark-paper"]
SKIP_BRANCH = re.compile(r"^origin/claude/immi-ai-history")


def branches(mirror):
    out = git(mirror, "for-each-ref", "--format=%(refname:short)", "refs/remotes/origin")
    names = [b for b in out.split() if b not in ("origin/HEAD", "origin")
             and not SKIP_BRANCH.match(b)]
    return [b for b in PREFERRED if b in names] + sorted(b for b in names if b not in PREFERRED)


def candidates(mirror):
    """(blob, branch, path) for every Edison-named JSON, Markdown or text file."""
    seen = []
    for b in branches(mirror):
        for line in git(mirror, "ls-tree", "-r", b).splitlines():
            meta, path = line.split("\t", 1)
            mode, kind, blob = meta.split()
            if kind != "blob" or not EDISON_PATH.search(path) or SKIP_PATH.search(path):
                continue
            if not re.search(r"\.(json|md|txt)$", path):
                continue
            seen.append((blob, b, path))
    return seen


def read_blobs(mirror, blobs):
    """Contents of each blob, read in one batch (a blobless clone fetches them)."""
    blobs = sorted(set(blobs))
    p = subprocess.run(["git", "-C", mirror, "cat-file", "--batch"],
                       input=("\n".join(blobs) + "\n").encode(), capture_output=True, check=True)
    data, out, i = p.stdout, {}, 0
    for _ in blobs:
        nl = data.index(b"\n", i)
        oid, kind, size = data[i:nl].decode().split()
        start = nl + 1
        out[oid] = data[start:start + int(size)].decode("utf-8", errors="replace")
        i = start + int(size) + 1
    return out


def task_dicts(d):
    """The task-like dicts in a parsed JSON file."""
    if isinstance(d, list):
        for x in d:
            yield from task_dicts(x)
        return
    if not isinstance(d, dict):
        return
    tid = d.get("task_id") or d.get("trajectory_id") or d.get("id")
    if isinstance(tid, str) and UUID.fullmatch(tid):
        yield tid, d
    for k in ("tasks",):
        if isinstance(d.get(k), list):
            yield from task_dicts(d[k])
    for k, v in d.items():
        if re.fullmatch(r"phase\d+|task\d*|[A-Z]", str(k)) and isinstance(v, (dict, list)):
            yield from task_dicts(v)


def md_field(text, name):
    m = re.search(r"^\s*[-*]\s*\*\*" + name + r":\*\*\s*`?([^`\n]+?)`?\s*$", text, re.M)
    return m.group(1).strip() if m else ""


def main(mirror, out_path):
    cands = candidates(mirror)
    texts = read_blobs(mirror, [c[0] for c in cands])
    tasks = {}

    def task(tid):
        return tasks.setdefault(tid, {
            "task_id": tid, "job": "", "created_at": "", "created_source": "", "status": "",
            "summary": "", "query": "", "query_source": "", "answer": "", "answer_source": "",
            "files": {}})

    def add_file(t, blob, branch, path):
        t["files"].setdefault(path, (blob, branch))

    # 1. JSON task files
    dir_tasks = collections.defaultdict(set)
    for blob, branch, path in cands:
        if not path.endswith(".json"):
            continue
        try:
            d = json.loads(texts[blob])
        except ValueError:
            continue
        for tid, rec in task_dicts(d):
            t = task(tid)
            add_file(t, blob, branch, path)
            dir_tasks[(branch, os.path.dirname(path))].add(tid)
            q = rec.get("query") or rec.get("task") or rec.get("question")
            if isinstance(q, str) and q.strip() and not t["query"]:
                t["query"], t["query_source"] = q, path
            a = rec.get("formatted_answer") or rec.get("answer")
            if not (isinstance(a, str) and a.strip()):
                # a full trajectory keeps the answer in its final environment frame
                frame = rec.get("environment_frame")
                st = frame.get("state") if isinstance(frame, dict) else None
                st = st.get("state") if isinstance(st, dict) else None
                a = st.get("answer") if isinstance(st, dict) else None
            if isinstance(a, str) and a.strip() and len(a) > len(t["answer"]):
                t["answer"], t["answer_source"] = a, path
            for key in ("job_name", "crow", "job", "task_type"):
                if isinstance(rec.get(key), str) and rec[key] and not t["job"]:
                    t["job"] = rec[key]
            for key in ("created_at", "submitted_at", "submitted", "started_at"):
                if isinstance(rec.get(key), str) and rec[key] and not t["created_at"]:
                    t["created_at"], t["created_source"] = rec[key], f"{path} ({key})"
            for key in ("status", "final_status", "result_status", "status_at_submission"):
                if isinstance(rec.get(key), str) and rec[key] and not t["status"]:
                    t["status"] = rec[key]
            for key in ("task_summary", "purpose", "query_summary", "headline"):
                if isinstance(rec.get(key), str) and rec[key] and not t["summary"]:
                    t["summary"] = rec[key]

    # 2. Markdown and text files
    prefix_of = collections.defaultdict(set)
    for tid in tasks:
        prefix_of[tid[:8]].add(tid)
    for blob, branch, path in cands:
        if path.endswith(".json"):
            continue
        text = texts[blob]
        tid = ""
        m = re.search(r"Task ID[^\n]*?(" + UUID.pattern + ")", text)
        if not m:
            # this repository's Markdown records write "TASK <id>" or "task `<id>`"
            m = re.search(r"\b(?:TASK|[Tt]ask)\b[\s:*`]{0,4}(" + UUID.pattern + ")", text)
        if m:
            tid = m.group(1)
        else:
            m = UUID.search(os.path.basename(path))
            if m:
                tid = m.group(0)
            else:
                ids = {x for p in PREFIX.findall(os.path.basename(path)) for x in prefix_of.get(p, ())}
                if len(ids) == 1:
                    tid = ids.pop()
                else:
                    here = dir_tasks.get((branch, os.path.dirname(path)), set())
                    if len(here) == 1 and os.path.basename(path).lower() != "readme.md":
                        tid = next(iter(here))
        if not tid:
            continue
        t = task(tid)
        prefix_of[tid[:8]].add(tid)
        add_file(t, blob, branch, path)
        if QUERY_NAME.search(path):
            if not t["query"]:
                t["query"], t["query_source"] = text, path
            continue
        if os.path.basename(path).lower() == "readme.md":
            continue
        if not t["job"]:
            t["job"] = md_field(text, "Job")
        if not t["status"]:
            t["status"] = md_field(text, "Status")
        if not t["summary"]:
            t["summary"] = md_field(text, "Summary")
        if not t["created_at"]:
            for name in ("Created at", "Submitted"):
                v = md_field(text, name)
                if v:
                    t["created_at"], t["created_source"] = v, f"{path} ({name})"
                    break
        if not t["answer"]:
            t["answer"], t["answer_source"] = text, path

    # 3. Markdown-only query: the "Question:" paragraph of a record
    for t in tasks.values():
        if t["query"] or not t["answer_source"].endswith(".md"):
            continue
        m = re.search(r"^Question:[ \t]*(.*?)(?=\n#|\Z)", t["answer"], re.M | re.S)
        if m and m.group(1).strip():
            t["query"], t["query_source"] = m.group(1).strip("\n"), \
                t["answer_source"] + " (markdown record)"

    # 4. The commit that added each file
    rows = []
    for t in sorted(tasks.values(), key=lambda x: x["task_id"]):
        files = []
        for path, (blob, branch) in sorted(t["files"].items()):
            log = git(mirror, "log", "--diff-filter=A", "--format=%H %aI", branch, "--", path)
            last = log.strip().splitlines()[-1].split() if log.strip() else ["", ""]
            files.append({"path": path, "branch": branch.replace("origin/", "", 1),
                          "blob": blob, "commit": last[0], "commit_date": last[1]})
        first = min((f for f in files if f["commit_date"]), key=lambda f: f["commit_date"],
                    default={"commit": "", "commit_date": ""})
        t["files"] = files
        t["first_commit"], t["first_commit_date"] = first["commit"], first["commit_date"]
        rows.append(t)
    # The reviewer search (PR #56): its one file holds the question and the answer,
    # which names and assesses the suggested reviewers. Only the question is kept.
    for t in rows:
        if t["task_id"] in WITHHELD:
            m = re.search(r"^Question:[ \t]*(.*?)(?=\n#|\Z)", t["query"], re.M | re.S)
            t["query"] = m.group(1).strip("\n") if m else ""
            t["query_source"] += " (Question: paragraph)"
            t["answer"], t["answer_source"] = "", ""
            t["withheld"] = WITHHELD[t["task_id"]]
    # the same redaction as the conversation records (redact.py, redactions.tsv)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from redact import apply_extra, redact
    for t in rows:
        for k in ("query", "answer", "summary"):
            if t[k]:
                t[k] = apply_extra(redact(t[k]))
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for t in rows:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"{len(rows)} Edison tasks from {len(cands)} files on {len(branches(mirror))} branches;"
          f" {sum(1 for t in rows if t['query'])} with a query,"
          f" {sum(1 for t in rows if t['answer'])} with an answer -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
