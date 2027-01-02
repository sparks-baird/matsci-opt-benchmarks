# Supplementary Material 2: history of the AI prompts and posted outputs

This folder holds a second supplementary file for the IMMI Data Descriptor
"Materials Science Optimization Benchmark Dataset for High-dimensional,
Multi-objective, Multi-fidelity Optimization of CrabNet Hyperparameters": a
history of the requests given to AI tools for this paper and its revision and
of what the tools posted in reply, built from public records by the scripts
below. It also holds draft AI-use statements for the manuscript and the
technical SI.

It is a history of prompts and posted outputs, not a set of complete session
logs. The Claude Code transcripts are not in a public archive, the GitHub
Copilot coding agent's session logs were not archived, local Claude Code
sessions left only their commits, and the log of the local Claude Code session
that drafted many of the requests from 2026-12-29 on is not public.

The scripts are adapted from `jmi/ai-history/` of
[vertical-cloud-lab/tensegrity-optimization](https://github.com/vertical-cloud-lab/tensegrity-optimization/tree/bf2923f47644677dc2360d0d5c7c09002cb10475/jmi/ai-history)
at commit `bf2923f47644677dc2360d0d5c7c09002cb10475`. The main differences:
no Part 2 (the team's technical discussion) and no paraphrases, a scope rule
(below), rows for requests drafted by the local Claude Code session, the
`@claude-orc` route, withheld outputs for the suggested reviewers, a check
that none of their names appears here, and the statements. The powder doser's
version is `paper/si_part2/` of vertical-cloud-lab/powder-doser.

## Files

| File | What it is |
|---|---|
| [`ai-history.pdf`](ai-history.pdf) | Supplementary Material 2: IMMI front page, summary and history (Section 1), session table (Section 2), every prompt word for word (Section 3), pointer to the companion file (Section 4), what is missing (Section 5) |
| [`ai-history-outputs.html`](ai-history-outputs.html) | Companion file, searchable in a browser: every prompt and posted output in full, one section per row (`#S001` ...) |
| [`checks.md`](checks.md) | Result of `check_history.py` |
| `statement-methods.tex` | Section 2.6 "Use of AI tools", to replace the subsection "Use of large language models" (keeps `\label{sec:methods-llm}`) |
| `statement-declaration.tex` | "Declaration of AI use" for the back matter: each tool, maker, model, access route, dates and use |
| `statement-acknowledgment.tex` | The second paragraph of the Acknowledgments, with the thanks to OpenAI kept and the rest moved to the declaration |
| `statement-si.tex` | A last section "Use of AI tools" for the technical SI, pointing to this file |
| `text/*.html`, `text/statement-*.tex` | The hand-written text, with `{{name}}` placeholders that `build_history.py` fills from the records (edit these, not the filled copies) |
| `data/sessions.csv` | The session table, with columns for requests drafted by the local session, rows that quote the reviews, and withheld outputs |
| `data/prompts.jsonl` | Each row's prompt word for word (and the first version if it was edited), S. G. Baird's words from the footnote of a drafted request, and the record ids of its outputs |
| `data/counts.json` | Every number in the PDF and the statements, and the sessions and commits left out by the scope rule |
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

Nothing new was put on Zenodo for this file.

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

- **Requests drafted by the local Claude Code session.** Sixteen requests
  posted from S. G. Baird's account from 2026-12-29 on were written by a local
  Claude Code session (Claude Opus 5.6) from his shorter prompts; each has a
  footnote that says so and quotes him. These rows are marked, both texts are
  shown, and only the footnote's quotation is treated as his own words.
- **ChatGPT** was used on the original manuscript; no log is known, and the
  file says no more than the acknowledgment does.
- **"Not recorded"** wherever the record shows no human check or reason. None
  is inferred.
- **Suggested reviewers.** The outputs of S012, S013 and S014 (the
  description of PR #56, Copilot's reply about the reviewer query, and the
  Edison answer) name and assess possible reviewers and are replaced by a
  note. `export_edison.py` keeps only the question of that task, and check 8
  confirms that no name from those texts appears in any file here.
- **Reviewers' comments** are kept where a prompt or output quotes them
  (S015, S018 and S044; the column `quotes_reviewers` of `sessions.csv`).
- **Redactions**: the archive's own, plus the rules in `redactions.tsv` (a
  Tactiq transcript link, a private repository link, a Google Drive notebook
  link and claude.ai session links). Cluster user names and home paths do not
  occur; the one cluster path in a prompt (`~/nobackup/autodelete`) names no
  user.

## The statements

The four `statement-*.tex` files are filled from `data/counts.json` by
`build_history.py` (templates in `text/`), so every number and date in them
comes from the records. They compile in `sn-jnl`. Sentences that only the
authors can vouch for are marked in a comment at the top of each file:

- Section 2.6, last sentence: "The authors reviewed all AI-generated output,
  edited it where needed, and take full responsibility for the content of
  this article."
- Declaration, last sentence: "The authors reviewed and edited all
  AI-generated content and accept full responsibility for the published
  material."

## Submitting it

IMMI asks for one PDF with all supplementary text, figures and tables, whose
first page starts with "Supplementary Material for:", the article title, the
journal, the authors, their affiliations and the corresponding author's
e-mail; the PDF here starts that way. Its tables and figures are numbered
S2-1, S2-2 and so on, so that they do not clash with the technical SI. Two
ways to submit it: as its own file (for example `ESM_2.pdf`, with the
companion as `ESM_3.html`), or appended to the technical SI PDF.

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
python3 -I $H/build_history.py /tmp/conversations-2026.jsonl.gz
PYTHON=python3 bash $H/make_pdf.sh
python3 -I $H/check_history.py /tmp/conversations-2026.jsonl.gz --live
```
