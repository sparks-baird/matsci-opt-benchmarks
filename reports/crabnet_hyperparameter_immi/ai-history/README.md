# Part 2 of the Supplementary Information: history of the AI prompts and posted outputs

This folder holds Part 2 of the Supplementary Information (`ESM_1.pdf`) of the
IMMI Data Descriptor "Materials Science Optimization Benchmark Dataset for
High-dimensional, Multi-objective, Multi-fidelity Optimization of CrabNet
Hyperparameters": a history of the requests given to AI tools for this paper
and its revision and of what the tools posted in reply, built from public
records by the scripts below. Part 1 is the technical SI
(`../supplementary.tex`). This folder also holds the AI-use statements for the
manuscript and for the last section of Part 1.

It is a history of prompts and posted outputs, not a set of complete session
logs. The Claude Code transcripts are not in a public archive, the GitHub
Copilot coding agent's session logs were not archived, local Claude Code
sessions left only their commits, and the log of the local Claude Code session
that drafted many of the requests from 2026-12-29 on is not public.

The scripts are adapted from `jmi/ai-history/` of
[vertical-cloud-lab/tensegrity-optimization](https://github.com/vertical-cloud-lab/tensegrity-optimization/tree/bf2923f47644677dc2360d0d5c7c09002cb10475/jmi/ai-history)
at commit `bf2923f47644677dc2360d0d5c7c09002cb10475`. The main differences:
no technical discussion of the team and no paraphrases, a scope rule
(below), rows for requests drafted by the local Claude Code session, the
`@claude-orc` route, withheld outputs for the suggested reviewers, a check
that none of their names appears here, and the statements. The powder doser's
version is `paper/si_part2/` of vertical-cloud-lab/powder-doser.

## Files

| File | What it is |
|---|---|
| [`ai-history.pdf`](ai-history.pdf) | Part 2, A4, without page numbers (the combined `ESM_1.pdf` numbers its pages): introduction, summary and history (Section 1), session table (Section 2), every prompt word for word (Section 3), pointer to the companion file (Section 4), what is missing (Section 5) |
| `build/part2_toc.json` | The page of each section (level 1) and subsection (level 2; level 3 for the period headings of Section 1.2) within Part 2, for the contents list and bookmarks of `ESM_1.pdf`; `in_contents` marks the entries for the contents list |
| [`ai-history-outputs.html`](ai-history-outputs.html) | Companion file, searchable in a browser: every prompt and posted output in full, one section per row (`#S001` ...). It is not uploaded: Part 2 and the statements link to it at a fixed commit (`COMPANION_COMMIT`, below) |
| [`checks.md`](checks.md) | Result of `check_history.py` |
| `statement-methods.tex` | Section 2.6 "Use of AI tools" of the manuscript (keeps `\label{sec:methods-llm}`) |
| `statement-acknowledgment.tex` | The second paragraph of the Acknowledgments, with the thanks to OpenAI kept and the rest moved to Section 2.6 |
| `statement-si.tex` | Section S-12 "Use of AI tools" of Part 1 (`\label{sec:si-ai}`): pointer to Part 2 and to the companion at its commit, and the table of agent sessions and runtime |
| `agent_runtime.py` | Counts the agent sessions started at the authors' request and adds up the agents' runtime (method in its header); writes `data/agent-runtime.csv` and `data/extra-values.json` |
| `data/agent-runtime.csv` | One row per agent session: route, workflow run and step (Claude Code on GitHub), work-session events (Copilot) or the local count, start and end, hours, and whether it is counted |
| `data/extra-values.json` | The counts and runtime from `agent_runtime.py` that `build_history.py` fills into the statements and Part 2 (`{{agent_...}}`) |
| `text/*.html`, `text/statement-*.tex` | The hand-written text, with `{{name}}` placeholders that `build_history.py` fills from the records (edit these, not the filled copies) |
| `data/sessions.csv` | The session table, with columns for requests drafted by the local session, rows that quote the reviews, and withheld outputs |
| `data/prompts.jsonl` | Each row's prompt word for word (and the first version if it was edited), S. G. Baird's words from the footnote of a drafted request, and the record ids of its outputs |
| `data/counts.json` | Every number in the PDF and the statements, the build settings (`reviews_mode`, `companion_commit`), and the sessions and commits left out by the scope rule |
| `data/paper-file-commits.tsv` | Commits to the manuscript, response letter, figures and analysis scripts on the revision branch, by author (Table S2-5) |
| `data/post-archive.jsonl` | Items posted on GitHub after the archive version (marked "pending") |
| `data/edison-tasks.jsonl` | The Edison tasks found on every branch, with query and answer (the reviewer task keeps its question only) |
| `data/commits.tsv`, `data/commits-meta.json`, `data/session-commits.tsv`, `data/pr-heads.tsv` | Commits of every branch, each session's own commits, pull-request branches |
| `figures/*.svg` | Figures S2-1 and S2-2 |
| `redactions.tsv` | The redactions this history adds to the archive's own, with the reason for each rule |

## Sources

- The Zenodo archive of this repository's GitHub conversations, built by the
  `conversations-archive` tool of byu-vcl: version DOI
  [10.5281/zenodo.25361543](https://doi.org/10.5281/zenodo.25361543) (all
  versions: [10.5281/zenodo.25361542](https://doi.org/10.5281/zenodo.25361542)),
  file `conversations-2026.jsonl.gz` (md5 `9fbadbad2a7152bf11cf0e1ba27ac5d5`),
  collected on 2026-12-17 with comments up to 2026-09-26. It is the only
  version so far.
- Items posted on GitHub after that version, fetched from the GitHub API by
  `fetch_post_archive.py` and marked "pending". The time of the last fetch is
  the cutoff, stated in the PDF and the companion file.
- The Edison task files on every branch (`export_edison.py`).
- The commits and commit trailers of every branch (`export_commits.sh`).

Nothing new was put on Zenodo for this history.

## Scope

The sessions behind this dataset's paper and revision: every session on
issues #50, #53, #55, #73 and #75 and pull requests #51, #54, #56, #60, #61,
#74 and #76 (`SCOPE_THREADS` in `sessions.py`); every Edison task whose files
are in the paper's folders; and every local session whose commits changed the
paper's files or the rerun code, plus the local commit of pull request #76.
Left out: two sessions on other threads (pull request #49, a package import
fix; issue #59, a request made before the Claude workflow existed, with no
reply), the local AI commits that changed only the workflow settings (pull
requests #57 and #62 to #72), and threads from before 2025. `counts.json`
lists them under `out_of_scope` and `local_commits_out_of_scope`.

## Judgment calls

- **Requests drafted by the local Claude Code session.** Twenty-six requests
  posted from S. G. Baird's account from 2026-12-29 on were written by a local
  Claude Code session (Claude Opus 5.6) from his shorter prompts; each has a
  footnote that says so and quotes him (the footnote of the last one points to
  the request it repeats, and is labeled as holding no words of his). These
  rows are marked, both texts are
  shown, and only the footnote's quotation is treated as his own words.
- **One row for that local session.** Local sessions are known only from their
  commits, grouped by day. The commits of 2027-01-01 and 2027-01-02 are one
  row (`LOCAL_SESSION` in `sessions.py`), because they are from the local
  session of 2026-12-29 to 2027-01-02, which the statements count as one
  session with one runtime.
- **Models from the run log.** A Claude Code run names its model only in the
  trailers of its commits. The two audits of 2027-01-02 made no commits, and
  the last session had made none when the record was fetched, so their model
  (Claude Fable 5.2) is entered by workflow run id (`RUN_MODEL` in
  `sessions.py`). The string `claude-fable-5-2` was found in the logs of the
  two audit runs with `gh run view <id> --log` on 2027-01-02; the log of the
  last run could not be read while it was running, and its model is the one
  that session reported.
- **A run the Action stopped before it started.** The request of
  2027-01-02T13:50:40Z (S066) got only the Action's notice that the pull
  request had been updated after the request; Claude Code did not start. It
  has a row and counts as an agent session, like the run cancelled after 26 s
  (S036), because its workflow run exists and the "Run Claude Code" step ran
  (12 s, which is its runtime); the request of 2026-09-18 had no run at all.
  Its model is "not recorded": the request names the model asked for, and the
  run's log names none that ran (`NOT_STARTED_RX` in `sessions.py`).
- **ChatGPT** was used on the original manuscript; no log is known, and the
  history says no more than the acknowledgment does.
- **Who decided what.** Section 1.5 lists the decisions the record shows S. G.
  Baird making; Sections 1.3 and 1.5 name the ones the tools made under his
  direction (the surrogate selection rule and the choice made with it, the
  design of the optimizer comparison within the scope he set, the analyses and
  statistics). Section 1.4 gives the tools' errors, including two that the tools
  found only late: the design described as a Sobol sequence with a completion
  rate computed from all 65,536 generated points, and held-out surrogate errors
  from cross-validation grouped by set.
- **"Not recorded"** wherever the record shows no human check or reason. None
  is inferred.
- **Suggested reviewers.** The outputs of S012, S013 and S014 (the
  description of PR #56, Copilot's reply about the reviewer query, and the
  Edison answer) name and assess possible reviewers and are replaced by a
  note. `export_edison.py` keeps only the question of that task, and check 8
  confirms that no name from those texts appears in any file here.
- **Reviewers' comments** are kept where a prompt or output quotes them
  (S015, S018 and S044, and the reply of S057, which repeats a phrase of
  S044; the column `quotes_reviewers` of `sessions.csv`), as S. G. Baird
  decided in January 2027. `REVIEWS=omit` still builds a version that
  replaces them with a note pointing to the response letter (rules in
  `OMIT_RULES` of `build_history.py`, companion written as
  `ai-history-outputs-reviews-omitted.html`), but that version is not
  submitted and is not kept in the repository.
- **Redactions**: the archive's own, plus the rules in `redactions.tsv` (a
  Tactiq transcript link, a private repository link, a Google Drive notebook
  link and claude.ai session links). Cluster user names and home paths do not
  occur; the one cluster path in a prompt (`~/nobackup/autodelete`) names no
  user.

## The statements

Section 2.6 is S. G. Baird's wording (January 2027); the manuscript has no
separate statement on AI use in its back matter. The three `statement-*.tex`
files are filled by `build_history.py` from
their templates in `text/`, so the counts, dates and runtime in them come from
`data/counts.json` and `data/extra-values.json`. They compile in `sn-jnl`.
Section 2.6 is copied into `../manuscript.tex` by hand;
Section S-12 is read by `../supplementary.tex` with `\input`.

`agent_runtime.py` counts the agent sessions started at the authors' request
(Claude Code as a GitHub Action, with and without the ORC connection, the
local Claude Code sessions, and the Copilot coding agent; not the Edison tasks
or the Claude Code request of 2026-09-18, which never ran) and adds up their
runtime: the "Run Claude Code" step of each workflow run, from the GitHub
Actions API, so the wait for an ORC approval is left out; Copilot's
`copilot_work_started` to `copilot_work_finished` events; and, for the local
session of 2026-12-29 to 2027-01-02, that session's own count from its log (not
public), which leaves out idle gaps of 10 minutes or more. The log of the
local session of 2026-09-26 no longer exists. A run still in progress is
listed and not added.

## Submitting it

IMMI asks for one PDF with all supplementary text, figures and tables, whose
first page starts with "Supplementary Material for:", the article title, the
journal, the authors, their affiliations and the corresponding author's
e-mail. That front page, and the one contents list, are Part 1's: `ESM_1.pdf`
is the technical SI (Part 1) followed by `ai-history.pdf` (Part 2), with page
numbers stamped on Part 2 and its sections added to Part 1's contents list and
to the bookmarks from `build/part2_toc.json`. Part 2 starts with its own
heading and has no front page, contents list or page numbers of its own. Its
tables and figures are numbered S2-1, S2-2 and so on, so that they do not
clash with Part 1. The companion file is not uploaded; Part 2 (Section 4, and
the links of its session table and Section 3) and Section S-12 link to it on
GitHub at a fixed commit.

## Rebuild

From the repository root, with Python 3, PyMuPDF and matplotlib (for example
in a virtual environment), Google Chrome or Chromium, `curl` and the GitHub
CLI (`fetch_post_archive.py` calls `gh api`; `data/pr-heads.tsv` was written
with `gh api` too):

```bash
H=reports/crabnet_hyperparameter_immi/ai-history
curl -sL -o /tmp/conversations-2026.jsonl.gz \
  https://zenodo.org/api/records/25361543/files/conversations-2026.jsonl.gz/content
git clone --filter=blob:none https://github.com/sparks-baird/matsci-opt-benchmarks /tmp/mirror
bash $H/export_commits.sh /tmp/mirror $H/data/commits.tsv
python3 -I $H/export_edison.py /tmp/mirror $H/data/edison-tasks.jsonl
python3 -I $H/fetch_post_archive.py /tmp/conversations-2026.jsonl.gz $H/data/post-archive.jsonl
python3 -I $H/export_session_commits.py /tmp/conversations-2026.jsonl.gz /tmp/mirror
python3 -I $H/agent_runtime.py /tmp/conversations-2026.jsonl.gz
python3 -I $H/build_history.py /tmp/conversations-2026.jsonl.gz
# commit the companion (and data/, figures/) first; then link to that commit
git add $H/ai-history-outputs.html $H/data $H/figures && git commit -m "AI history: companion"
COMPANION_COMMIT=$(git rev-parse --short=7 HEAD) python3 -I $H/build_history.py /tmp/conversations-2026.jsonl.gz
PYTHON=python3 bash $H/make_pdf.sh
python3 -I $H/check_history.py /tmp/conversations-2026.jsonl.gz --live
```

The second `build_history.py` run must not follow a new fetch: the companion
does not depend on `COMPANION_COMMIT`, so it stays identical to the committed
copy, and only `build/`, the PDF and the statements change.
