# Checks of the AI history (Part 2 of the Supplementary Information)

Run by `check_history.py` on the build of 2027-01-02. All checks passed.

## 1. Every session in the records has a row

- requests mentioning @claude (people's comments, reviews, issues): 43 in the records, 43 with a row
- requests mentioning @copilot (outside code spans): 11 in the records, 11 with a row
- Claude Code replies (claude[bot] comments): 42 in the records, 42 with a row
- Copilot coding-agent replies: 12 in the records, 12 with a row
- Copilot code reviews: 0 in the records, 0 with a row
- Threads in scope: 50, 51, 53, 54, 55, 56, 60, 61, 73, 74, 75, 76. Requests and replies of AI tools on other threads, left out by that rule: 9 (threads 49, 57, 59, 62, 63, 64, 66, 68, 77)
- Copilot work periods (copilot_work_started events): 14 in the records, 14 with a row
- Edison tasks in the task files of every branch (data/edison-tasks.jsonl): 3, 3 with a row; the 2 task ids named in the paper's folders of this checkout are all among them: True
- Rows in the session table: 62; rows in prompts.jsonl: 62

## 2. Prompt text matches the records exactly

- 3 of 3 Edison queries equal the query in the task files (after redaction), character for character
- 57 of 57 prompts equal the text of their archived (or pending) record, character for character
- 2 of 2 edited prompts give the first revision exactly as the archive's edit record holds it
- No prompt is exempt: each must equal its record
- 60 of 60 prompts are printed character for character in the document the PDF is made from
- 60 of 60 prompts are given character for character in the companion file
- Requests drafted by the local Claude Code session: 21; printed with the note and with S. G. Baird's words from the footnote, before the request as posted: 21
- PDF text: 40 of 40 randomly chosen prompts are found in the PDF's extracted text (whitespace ignored, since the PDF wraps lines)
- PDF: 56 pages

## 3. GitHub links have the right form

- 112 of 112 links in the session table (requests and follow-ups) have the form of their record kind and carry the record's thread number and id
- Rows whose only link is an Actions run: 0

## 4. A random sample of 40 links, checked live on GitHub

- 40 of 40 sampled links resolve: the GitHub API returns the record with exactly this html_url, and the page loads (HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/issues/75#issuecomment-8296881038 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-5839888869 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-8239458552 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-8304060012 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/60#issuecomment-5853158306 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/issues/75 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-4393354192 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-5836811751 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/51#issuecomment-2941402528 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/51#issuecomment-2941403848 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-5839295847 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/61#issuecomment-5848241686 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-8306075999 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-5839526004 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/issues/73 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-5840411203 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/61#issuecomment-8195524168 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-8197064314 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-8283786501 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-8292206810 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-5845521254 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-4407521669 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-5839307092 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/56#issuecomment-4596078302 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-8299547950 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-5839602606 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-5840440605 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/51#issuecomment-2941720320 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-4392375458 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-5840574687 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/issues/73#issuecomment-8237878677 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-8299549057 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/61#issuecomment-5851606440 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/61#issuecomment-5851612536 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-8295517949 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/issues/53 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/60#issuecomment-5852071163 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/issues/73#issuecomment-8206251490 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-4392242394 (API html_url matches, page HTTP 200)
  - ok: https://github.com/sparks-baird/matsci-opt-benchmarks/pull/54#issuecomment-8297163167 (API html_url matches, page HTTP 200)

## 5. Credentials, private links and personal details

- Flags left after the allowed list: 0
- Other GitHub repositories linked: 10 (pytorch/pytorch, sparks-baird/CrabNet, sparks-baird/CrabNet.git, sparks-baird/crabnet-hyperparameter, sparks-baird/crabnet-hyperparameter.git, user-attachments/assets, user-attachments/files, vertical-cloud-lab/byu-vcl, vertical-cloud-lab/powder-doser, vertical-cloud-lab/tensegrity-optimization)
  - checked live: every one loads without signing in (HTTP 200, after any redirect)
- Records changed by the extra redactions in redactions.tsv: 12

## 6. Quotations in the history text are exact

- text/history.html: 30 of 30 quoted passages are found word for word in the records; 30 of them link to the comment, review, issue or pull request they quote, and each of those is found in that item

## 7. No em or en dashes in the hand-written text

- Files checked: 20 (text/, README.md, redactions.tsv, the filled statements and build_history.py, whose labels and notes are printed)
- Files with an em or en dash: none

## 8. No suggested reviewer's name is in a published file

- Texts left out and read for names: 3; name-like word pairs in them that no other record has: 73; files searched: 33
- Files that contain one of those names: none

## 9. The editor's and reviewers' comments

- Build setting REVIEWS=keep. Rows whose prompt or outputs quote the comments: S015, S018, S044, S057
- Runs of 8 words of the comments in the printed files: build/ai-history.html 1136; ai-history-outputs.html 1136; ai-history.pdf (text) 1136
