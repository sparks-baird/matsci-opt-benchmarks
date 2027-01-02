#!/usr/bin/env python3
"""Agent sessions and agent runtime, for the AI-use statements (Section 2.6 and S-12).

Sessions are the rows of this history in which an agent ran at a person's request:
Claude Code as a GitHub Action (@claude, and @claude-orc with the connection to BYU's
cluster), the local Claude Code sessions (known from their commits), and the GitHub
Copilot coding agent. Not counted: the @claude request of 2026-09-18, which never ran
(the workflow did not exist yet), and the Edison tasks.

Runtime:
- Claude Code on GitHub: the "Run Claude Code" step of each session's workflow run (and
  "Run Claude Code on the fallback model", where that step ran), from started_at to
  completed_at in the GitHub Actions API. The run is the one the session's reply links
  to; where the reply links none, the first run of the workflow created within three
  minutes after the request whose Claude step ran. The step starts when the job starts,
  so time spent waiting for the approval of an @claude-orc run is not counted. A run
  still in progress is listed and not added. A run that the Action stopped before Claude
  Code started (the pull request was updated after the request) is counted like any other,
  with the few seconds its step ran.
- Copilot coding agent: from the session's copilot_work_started event to the next
  copilot_work_finished event on the same pull request (timeline events in the records).
- Local Claude Code: the session of 2026-12-29 to 2027-01-02 ran for about 1.5 h by its
  log, leaving out idle gaps of 10 minutes or more. That log is not public, so the value
  is an input here (LOCAL_HOURS, that session's own count from the log). The log of the
  local session of 2026-09-26 no longer exists, so that session adds no runtime.

Usage, from the repository root (needs the GitHub CLI, and the same inputs as
build_history.py):
    python3 -I reports/crabnet_hyperparameter_immi/ai-history/agent_runtime.py ARCHIVE.jsonl.gz

Writes data/agent-runtime.csv (one row per agent session) and data/extra-values.json,
whose values build_history.py fills into the statements ({{agent_...}}).
"""

import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_history as B  # noqa: E402
import sessions as S  # noqa: E402

REPO = "sparks-baird/matsci-opt-benchmarks"
STEPS = ("Run Claude Code", "Run Claude Code on the fallback model")
# The local session of 2026-12-29 to 2027-01-02 (row of its commits, S050 in the January 2027
# build): hours of activity in its log, idle gaps of 10 minutes or more left out.
LOCAL_HOURS = {"2027-01-01": 1.5}
LOCAL_SOURCE = ("the session's log (not public), idle gaps of 10 min or more left out, "
                "that session's own count")


def gh(path):
    out = subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def t(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")


def claude_steps(run_id):
    """The Claude steps of a workflow run, over all its attempts."""
    out = []
    jobs = gh(f"repos/{REPO}/actions/runs/{run_id}/jobs?filter=all&per_page=100")["jobs"]
    for j in jobs:
        for st in j.get("steps") or []:
            ran = st.get("conclusion") not in ("skipped", None) or st.get("status") == "in_progress"
            if st["name"] in STEPS and ran:
                out.append({"job": j["name"], "attempt": j.get("run_attempt", 1), "step": st["name"],
                            "status": st["status"], "conclusion": st.get("conclusion") or "",
                            "started": st.get("started_at") or "", "completed": st.get("completed_at") or ""})
    return out


def find_run(start, taken):
    """The first Claude Code workflow run created within 3 minutes after a request whose
    Claude step ran (for replies that link no run)."""
    t0 = t(start)
    rng = f"{(t0 - timedelta(seconds=5)):%Y-%m-%dT%H:%M:%SZ}..{(t0 + timedelta(minutes=3)):%Y-%m-%dT%H:%M:%SZ}"
    runs = gh(f"repos/{REPO}/actions/workflows/claude.yml/runs?created={rng}&per_page=100")["workflow_runs"]
    for r in sorted(runs, key=lambda r: r["created_at"]):
        if str(r["id"]) in taken:
            continue
        if claude_steps(r["id"]):
            return str(r["id"])
    return ""


def main():
    archive = sys.argv[1]
    rec = S.Records(archive, os.path.join(HERE, "data", "post-archive.jsonl"))
    commits = S.load_commits(os.path.join(HERE, "data", "commits.tsv"))
    B.S_commits.update(commits)
    sc = defaultdict(list)
    with open(os.path.join(HERE, "data", "session-commits.tsv"), encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            sc[row["session_key"]].append(row["sha"])
    sessions = S.build_sessions(rec, commits, os.path.join(HERE, "data", "edison-tasks.jsonl"),
                                None, session_commits=sc)

    rows = []
    taken = {r for s in sessions for r in s.get("run_ids") or []}
    for s in sessions:
        route = s["route"]
        if s["tool"] == "Claude Code" and route.startswith("GitHub Action"):
            if s["status"] == "no reply recorded":
                continue                       # the request of 2026-09-18, before the workflow existed
            group = "Claude Code on GitHub, ORC" if "orc" in route else "Claude Code on GitHub"
            ids = list(s.get("run_ids") or [])
            how = "linked in the reply"
            if not ids:
                rid = find_run(s["start"], taken)
                ids, how = ([rid], "matched by time") if rid else ([], "no run found")
                taken.update(ids)
            for rid in ids:
                for st in claude_steps(rid) or [{}]:
                    done = st.get("status") == "completed"
                    hours = (t(st["completed"]) - t(st["started"])).total_seconds() / 3600 if done else None
                    rows.append({"row": s["sid"], "group": group, "start_utc": s["start"],
                                 "run_id": rid, "run_found": how, "job": st.get("job", ""),
                                 "attempt": st.get("attempt", ""), "step": st.get("step", ""),
                                 "conclusion": st.get("conclusion") or st.get("status", ""),
                                 "started": st.get("started", ""), "finished": st.get("completed", ""),
                                 "hours": "" if hours is None else f"{hours:.4f}",
                                 "counted": "yes" if done else "no (still running)"})
        elif s["tool"] == "Claude Code":
            day = s["start"][:10]
            h = LOCAL_HOURS.get(day)
            rows.append({"row": s["sid"], "group": "Claude Code, local", "start_utc": s["start"],
                         "run_id": "", "run_found": "", "job": "", "attempt": "", "step": "",
                         "conclusion": "", "started": "", "finished": "",
                         "hours": "" if h is None else f"{h:.4f}",
                         "counted": f"yes ({LOCAL_SOURCE})" if h is not None
                         else "no (the session's log no longer exists)"})
        elif s["tool"] == "GitHub Copilot" and B.tool_label(s) == "Copilot coding agent":
            w = s.get("_work") or {}
            f = w.get("_finish") or {}
            hours = ((t(f["created_at"]) - t(w["created_at"])).total_seconds() / 3600
                     if w and f else None)
            rows.append({"row": s["sid"], "group": "Copilot coding agent", "start_utc": s["start"],
                         "run_id": "", "run_found": "", "job": "", "attempt": "",
                         "step": "copilot_work_started to copilot_work_finished",
                         "conclusion": f.get("event", ""), "started": w.get("created_at", ""),
                         "finished": f.get("created_at", ""),
                         "hours": "" if hours is None else f"{hours:.4f}",
                         "counted": "yes" if hours is not None else "no (no finish event)"})

    with open(os.path.join(HERE, "data", "agent-runtime.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    groups = ["Claude Code on GitHub", "Claude Code on GitHub, ORC", "Claude Code, local",
              "Copilot coding agent"]
    slug = {"Claude Code on GitHub": "claude_github", "Claude Code on GitHub, ORC": "claude_orc",
            "Claude Code, local": "claude_local", "Copilot coding agent": "copilot"}
    by_sid = {s["sid"]: s for s in sessions}
    months = ["January", "February", "March", "April", "May", "June", "July", "August",
              "September", "October", "November", "December"]

    def text_date(d):
        return f"{int(d[8:10])} {months[int(d[5:7]) - 1]} {d[:4]}"

    vals, hours = {}, {}
    for g in groups:
        rs = [r for r in rows if r["group"] == g]
        sids = sorted({r["row"] for r in rs})
        timed = [r for r in rs if r["hours"] and r["counted"].startswith("yes")]
        hours[g] = sum(float(r["hours"]) for r in timed)
        k = slug[g]
        vals[f"agent_n_{k}"] = len(sids)
        vals[f"agent_n_{k}_timed"] = len({r["row"] for r in timed})
        vals[f"agent_h_{k}"] = f"{hours[g]:.1f}"
        dates = sorted(by_sid[x]["start"][:10] for x in sids)
        vals[f"agent_first_{k}"], vals[f"agent_last_{k}"] = dates[0], dates[-1]
        vals[f"agent_first_{k}_text"], vals[f"agent_last_{k}_text"] = text_date(dates[0]), text_date(dates[-1])
        models = defaultdict(int)
        for x in sids:
            models[B.model_label(by_sid[x])] += 1
        named = sorted(((m, n) for m, n in models.items() if m != "not recorded"), key=lambda kv: (-kv[1], kv[0]))
        cell = ", ".join(f"{m.replace(' (selector)', '').replace(' (1M)', ' with 1M context')} ({n})"
                         for m, n in named)
        if models.get("not recorded"):
            cell += f"; not recorded ({models['not recorded']})"
        vals[f"agent_models_{k}"] = cell
    norun = [x for x in sessions if x["tool"] == "Claude Code" and x["status"] == "no reply recorded"]
    vals["agent_n_norun"] = len(norun)
    vals["agent_norun_date"] = ", ".join(x["start"][:10] for x in norun)
    vals["agent_norun_date_text"] = ", ".join(text_date(x["start"][:10]) for x in norun)
    vals["agent_n_rows"] = len(sessions)
    n_claude = sum(vals[f"agent_n_{slug[g]}"] for g in groups[:3])
    vals["agent_n_claude"] = n_claude
    vals["agent_n_claude_github_all"] = vals["agent_n_claude_github"] + vals["agent_n_claude_orc"]
    vals["agent_n_sessions"] = n_claude + vals["agent_n_copilot"]
    vals["agent_n_running"] = sum(1 for r in rows if r["counted"] == "no (still running)")
    vals["agent_running_rows"] = ", ".join(r["row"] for r in rows if r["counted"] == "no (still running)")
    vals["agent_h_claude_github_all"] = f"{hours[groups[0]] + hours[groups[1]]:.1f}"
    total_h = sum(hours.values())
    vals["agent_h_total"] = f"{total_h:.1f}"
    vals["agent_h_total_about"] = f"{round(total_h / 10) * 10:.0f}"
    with open(os.path.join(HERE, "data", "extra-values.json"), "w", encoding="utf-8") as fh:
        json.dump(vals, fh, indent=1, sort_keys=True)
    for k in sorted(vals):
        print(k, vals[k])


if __name__ == "__main__":
    main()
