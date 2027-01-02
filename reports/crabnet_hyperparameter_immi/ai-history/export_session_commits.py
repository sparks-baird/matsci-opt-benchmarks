#!/usr/bin/env python3
"""Find the commits each AI session pushed to its own branch.

Adapted from jmi/ai-history/export_session_commits.py of
vertical-cloud-lab/tensegrity-optimization at bf2923f (see README.md).

Many replies do not name their commits. For those, the record still shows the
branch the run worked on (Claude Code's reply links its branch; a Copilot
session works on its pull request's head branch, data/pr-heads.tsv) and the
run's start and end times. This script lists the commits on that branch,
authored by the tool's bot account, between the session's start and one
minute after its end, and writes them to data/session-commits.tsv. The build
reads that file, so it does not need the mirror.

Usage, from the repository root (needs a blobless mirror, see export_commits.sh):

    python3 -I reports/crabnet_hyperparameter_immi/ai-history/export_session_commits.py ARCHIVE.jsonl.gz /tmp/mirror
"""

import csv
import os
import re
import subprocess
import sys
from datetime import timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import sessions as S  # noqa: E402

BRANCH_RX = [
    re.compile(r"matsci-opt-benchmarks/tree/((?:claude|copilot)/[A-Za-z0-9._/\-]+?)(?=[)\s\"'`#?]|$)"),
    re.compile(r"branch `((?:claude|copilot)/[A-Za-z0-9._/\-]+)`"),
]


def main():
    archive, mirror = sys.argv[1], sys.argv[2]
    rec = S.Records(archive, os.path.join(HERE, "data", "post-archive.jsonl"))
    commits = S.load_commits(os.path.join(HERE, "data", "commits.tsv"))
    heads = {}
    with open(os.path.join(HERE, "data", "pr-heads.tsv"), encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            heads[int(row["number"])] = row["head"]
    sessions = S.build_sessions(rec, commits, None, None,
                                session_commits={})
    remote = set(subprocess.run(["git", "-C", mirror, "branch", "-r", "--format=%(refname:short)"],
                                capture_output=True, text=True).stdout.split())
    rows = []
    for s in sessions:
        if s["route"] not in ("GitHub Action (@claude)", "GitHub Action (@claude-print)",
                              "GitHub Action (@claude-orc)", "coding agent (@copilot)", "coding agent"):
            continue
        if not s["outputs"] and not s.get("_work"):
            continue
        branches = []
        if s["tool"] == "Claude Code":
            bot = "claude[bot]"
            last = s["outputs"][-1] if s["outputs"] else None
            text = (last or {}).get("body") or ""
            for rx in BRANCH_RX:
                for m in rx.finditer(text):
                    b = m.group(1).rstrip(".")
                    if b not in branches:
                        branches.append(b)
            # Only a branch the reply names: two runs can push to one pull
            # request's branch at the same time, so the thread's branch alone
            # does not say which run made a commit.
            ends = [S.ts(o.get("updated_at") or o.get("created_at")) for o in s["outputs"]]
            start, end = S.ts(s["start"]), max(ends) if ends else None
        else:
            bot = "copilot-swe-agent[bot]"
            e = s.get("_work")
            if not e:
                continue
            n = e.get("number")
            if n in heads:
                branches.append(heads[n])
            start = S.ts(e["created_at"])
            f = e.get("_finish")
            end = S.ts(f["created_at"]) if f else start + timedelta(hours=1)
        if not end:
            continue
        for b in branches:
            if f"origin/{b}" not in remote:
                continue
            out = subprocess.run(
                ["git", "-C", mirror, "log", f"origin/{b}", "--format=%H%x09%an%x09%aI",
                 f"--since={S.iso(start - timedelta(minutes=1))}",
                 f"--until={S.iso(end + timedelta(minutes=1))}"],
                capture_output=True, text=True).stdout
            for line in out.splitlines():
                sha, author, date = line.split("\t")
                d = S.ts(date)
                if author == bot and start - timedelta(minutes=1) <= d <= end + timedelta(minutes=1):
                    rows.append((s["key"], b, sha))
    seen = set()
    path = os.path.join(HERE, "data", "session-commits.tsv")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("session_key\tbranch\tsha\n")
        for r in rows:
            if (r[0], r[2]) in seen:
                continue
            seen.add((r[0], r[2]))
            fh.write("\t".join(r) + "\n")
    print(f"{len(seen)} session-commit pairs written to {path}")


if __name__ == "__main__":
    main()
