#!/usr/bin/env python3
"""Fetch the GitHub items posted after the Zenodo conversation archive.

The archive version this history is built from (10.5281/zenodo.25361543) was
collected up to 2026-12-17; its newest issue or pull request is from
2026-12-12 and its newest comment from 2026-09-26. This script fetches, from the GitHub REST API, every issue, pull request, issue
comment, review comment, review and timeline event updated since SINCE, and
writes the ones the archive does not hold to data/post-archive.jsonl in the
archive's own record layout (kind, number, id, node_id, user, body, ...), with
"source": "github-pending". Their Zenodo permalink is "pending" until a new
archive version holds them.

Text is redacted by the same rules the archive states (credentials, tokens,
keys, e-mail addresses, IP addresses, phone numbers, share links), so the
pending items are treated like the archived ones.

Usage (needs the GitHub CLI, logged in; the repository is public, so any
token with public read access works):

    python3 -I reports/crabnet_hyperparameter_immi/ai-history/fetch_post_archive.py ARCHIVE.jsonl.gz OUT.jsonl
"""

import gzip
import json
import subprocess
import sys
from datetime import datetime, timezone

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from redact import redact  # noqa: E402

REPO = "sparks-baird/matsci-opt-benchmarks"
SINCE = "2026-09-20T00:00:00Z"


def gh_pages(path):
    """All items of a paginated GitHub REST list, via `gh api --paginate`."""
    out = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", path],
        check=True, capture_output=True, text=True,
    ).stdout
    pages = json.loads(out)
    items = []
    for page in pages:
        items.extend(page if isinstance(page, list) else [page])
    return items


def login(u):
    return (u or {}).get("login")


def app(item):
    a = item.get("performed_via_github_app") or {}
    return a.get("slug")


def number_from(url):
    return int(url.rstrip("/").rsplit("/", 1)[1])


def main():
    archive, out_path = sys.argv[1], sys.argv[2]
    raw = gzip.open(archive, "rb").read().decode("utf-8")
    have = set()
    for line in raw.split("\n"):  # split on \n only: bodies can hold U+2028
        if not line.strip():
            continue
        r = json.loads(line)
        if "id" in r and r.get("kind") in (
            "issue", "pull_request", "issue_comment", "review_comment",
            "review", "event",
        ):
            have.add((r["kind"], r["id"]))

    captured = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    recs = []

    def add(rec):
        key = (rec["kind"], rec["id"])
        if key in have:
            return
        have.add(key)
        for f in ("body", "title"):
            if rec.get(f):
                rec[f] = redact(rec[f])
        rec.update(repo=REPO, captured=captured, source="github-pending")
        recs.append(rec)

    issues = gh_pages(f"repos/{REPO}/issues?state=all&since={SINCE}&per_page=100")
    for it in issues:
        kind = "pull_request" if "pull_request" in it else "issue"
        add(dict(
            kind=kind, number=it["number"], id=it["id"], node_id=it["node_id"],
            title=it["title"], body=it.get("body") or "", state=it["state"],
            user=login(it["user"]), created_at=it["created_at"],
            updated_at=it["updated_at"], closed_at=it.get("closed_at"),
            via_app=app(it), url=it["html_url"],
        ))

    for c in gh_pages(f"repos/{REPO}/issues/comments?since={SINCE}&per_page=100"):
        add(dict(
            kind="issue_comment", number=number_from(c["issue_url"]),
            id=c["id"], node_id=c["node_id"], body=c.get("body") or "",
            user=login(c["user"]), author_association=c.get("author_association"),
            created_at=c["created_at"], updated_at=c["updated_at"],
            via_app=app(c), url=c["html_url"],
        ))

    for c in gh_pages(f"repos/{REPO}/pulls/comments?since={SINCE}&per_page=100"):
        add(dict(
            kind="review_comment", number=number_from(c["pull_request_url"]),
            id=c["id"], node_id=c["node_id"], review_id=c.get("pull_request_review_id"),
            in_reply_to=c.get("in_reply_to_id"), path=c.get("path"),
            line=c.get("line"), body=c.get("body") or "", user=login(c["user"]),
            created_at=c["created_at"], updated_at=c["updated_at"],
            url=c["html_url"],
        ))

    for it in issues:
        if "pull_request" not in it:
            continue
        for rv in gh_pages(f"repos/{REPO}/pulls/{it['number']}/reviews?per_page=100"):
            if (rv.get("submitted_at") or "") < SINCE:
                continue
            add(dict(
                kind="review", number=it["number"], id=rv["id"],
                node_id=rv["node_id"], state=rv["state"], body=rv.get("body") or "",
                user=login(rv["user"]), submitted_at=rv.get("submitted_at"),
                url=rv["html_url"],
            ))

    for ev in gh_pages(f"repos/{REPO}/issues/events?per_page=100"):
        if ev["created_at"] < SINCE:
            continue
        add(dict(
            kind="event", number=(ev.get("issue") or {}).get("number"),
            id=ev["id"], event=ev["event"], actor=login(ev.get("actor")),
            created_at=ev["created_at"], commit=ev.get("commit_id"),
            assignee=login(ev.get("assignee")),
        ))

    recs.sort(key=lambda r: (r.get("created_at") or r.get("submitted_at") or "", r["id"]))
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(recs)} items not in the archive written to {out_path}")


if __name__ == "__main__":
    main()
