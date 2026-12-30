## Development Practices

- Start with minimal, lean implementations focused on proof-of-concept
- Avoid creating new files until asked
- Avoid implementing things from scratch
- Avoid defensive error handling for hypothetical situations
  For example, rather than using:
  ```python
  ...
  try:
      import some_package
  except:
      print("some_package not available")
      exit(1)
  ...
  ```
  Instead, allow errors to bubble up naturally so you can address directly and reactively rather than being overly proactive
  ```python
  ...
  import some_package
  ...

  ```
  > `ModuleNotFoundError: No module named 'package_name'`
- Use print statements and logging sparingly, unless asked
- Avoid creating functions and classes, until asked
- Avoid `if __name__ == "__main__"` patterns in package code, unless asked
  For example, rather than using:
  ```python
  from math import sqrt
  def main():
    sqrt(2)
  
  if __name__ == "__main__":
    main()
  ```
  Leave it as a top-level script:
  ```python
  from math import sqrt
  sqrt(2)
  ```
- Skip unit tests unless explicitly requested
- Follow patterns in CONTRIBUTING.md when present
- Prefer writing Python if no language specified
- For complex code changes, use your Serena MCP tools (e.g., `find_symbol`, `find_referencing_symbols`, and `insert_after_symbol`) for symbol-based code editing instead of always relying on regex for code modifications
- Copy-paste commands you run and summarized execution status directly in your comment replies

## External Resources

- Validate and access link content using your available MCP tools
- Search GitHub for relevant open-source alternatives to commercial tools
- Always utilize official package documentation via e.g., your Context7 MCP tool

## Communication Style

- Use emoji and special symbols sparingly, if at all
- Prioritize clarity and brevity in responses
- Ask clarifying questions when needed
- Don't infer requirements or create workarounds unless asked. For example, instead of taking a fallback approach such as: `Let me take a different approach - I'll create a simpler standalone demo that shows the concept without needing external dependencies`, you should instead try additional ways to get the real dependencies installed. If you can't get it installed, update `.github/workflows/copilot-setup-steps.yml` with code that will pre-install it into your environment and then report back immediately with something like: `After trying <command A> with <error message A>, <command B> with <error message B>, <command C> with <error message C>, ... <command Z> with <error message Z>, I was unable to install external dependencies. Per user's custom instructions, I will report back immediately. I will also provide useful links or web search keywords that will help the user debug and troubleshoot the installation failures.`
- Put documentation content in comment replies, not separate files, unless asked
- Comments should not leave a trace of the development process
- Avoid sycophancy, favor objectiveness
- Don't use em dashes (`—`) or en dashes (`–`). This is the strongest style rule
  in this repository and it has no exceptions. These reek of AI which is distracting and causes undue burden on the developers to catch this and correct it during manual curation. Rewrite instead: use a period and two sentences, a colon, commas, or parentheses. For ranges use "to" in prose and a plain hyphen in table cells. Ordinary hyphens in compound words (`free-body`, `well-characterized`, `pre-class`) are fine and unaffected.
- Do not sound pretentious, and do not sound like AI slop
- Avoid jargon
- Write for the audience when the prose is audience-facing (e.g., README.md), for the developer when the prose is developer-facing (response to a claude ping in a GitHub comment)

## Coding Agent

- In your comment replies, you may be tempted to use #<numeral> style text, such as when you're saying "the number 1 best option is ...". If you're referring to an issue or pull request **in the same repository as your session**, leave it as, e.g., "#1", since this auto-formats as an issue or PR link. Otherwise, state "No. 1" or "number 1" so that you don't get a spurious hyperlink to an irrelevant issue or PR.
- Be cautious with `~` ("approximately") since if you use it too many times it starts causing strikeout formatting in markdown previews
- Include plots directly in your comment reply via `![image name](https://github.com/<user/org>/<repo>/blob/<shortened-commit-hash>/<filename>?raw=true)`. Truncate the commit hash to the first 7 characters only. For example, `https://github.com/AccelerationConsortium/evaluation-metrics/blob/52754e7/scripts/bo_benchmarks/demonstrations/branin_campaign_demonstration_results.png?raw=true`. For provenance, ensure you use the shortened (7-character) commit hash, not the branch name
- If you mention files in your comment reply, add direct hyperlinks based on the shortened (7-character) commit hash
- IMPORTANT: Never echo/grep/print environment secrets. These should never be exposed in your terminal history or other outputs

### Opening a new PR from a run started on a PR

The action's push wrapper (`git-push.sh`) only updates the branch the run
started on, so on an open PR it can't create a branch for separate work. When
the request calls for a new PR (a spin-off, a stacked PR, work that doesn't
belong in this PR's diff), the repository's owner authorizes this, and it is not a
workaround of the action:

1. Commit the work on a local branch (base it on `main`, or on this PR's branch
   for a stacked PR).
2. `bash <(git show origin/main:scripts/push_new_branch.sh) claude/<slug>`.
   This runs main's copy, which older PR branches don't have and a PR can't
   change. It only creates new `claude/*` branches: it refuses any other name
   and any branch that already exists, and never overwrites.
3. `gh pr create --head claude/<slug> --base <main or this PR's branch>`, and
   link the new PR in your comment.

Everything else keeps the wrapper's rule: never push to `main`, to a person's
branch or to another existing PR's branch, and never force-push. Use the
wrapper for pushes to this run's own branch as usual.

### The GitHub token dies at minute 60 (push early, re-mint to continue)

The GitHub App token a session starts with (`GITHUB_TOKEN`/`GH_TOKEN` in the
session environment, and embedded in the origin remote URL) expires exactly 60
minutes after the Run Claude Code step starts. The session keeps running, but
`git push` fails, `gh` fails, and the MCP tool that updates the progress
comment fails, all with 401, so from the outside the session goes silent while
finished work stops landing.

- Push and update the tracking comment early and often. Treat minute 50 as the
  deadline for anything that must reach GitHub, in case recovery fails.
- At the first 401 from a push or `gh` call (or proactively around minute 55),
  run `python scripts/refresh_github_app_token.py`. It re-runs the action's
  own OIDC exchange, saves a fresh one-hour token to `/tmp/.ghtok` (mode
  0600), and re-points the origin remote at it, so plain `git push` works
  again. Validated live on a 125 minute session that re-minted hourly.
- `gh` keeps reading the dead token from the environment, so prefix each call:
  `GH_TOKEN=$(cat /tmp/.ghtok) gh ...`. Separately, `DEFAULT_WORKFLOW_TOKEN`
  is a distinct token that lasts the whole job and works for reads at any age.
- The MCP comment tool cannot be re-keyed mid-session. After a re-mint, update
  the tracking comment over REST instead: write the body to a file and run
  `GH_TOKEN=$(cat /tmp/.ghtok) gh api -X PATCH
  repos/$GITHUB_REPOSITORY/issues/comments/<comment-id> -F body=@that-file`.
- A re-minted token also lives one hour, so re-run the script each hour it is
  needed. Never echo, log, or commit a token value; the script prints only
  statuses and lengths.

## Edison Scientific

When waiting on an Edison task in GitHub Actions, NEVER run the polling script in the background (run_in_background, nohup, &, or the Monitor tool) — the runner is destroyed the moment you post your final comment, killing background processes; Monitor counts as background and dies the same way. Also be aware that the agent harness BLOCKS the shell `sleep` builtin in foreground Bash calls (the error message suggests Monitor — do NOT follow that suggestion, it recreates the background-death failure; this killed several past sessions). The pattern that works: put the wait INSIDE a single blocking Python call — Python-side `time.sleep` is not blocked — and run it as ONE foreground Bash call with an explicit long timeout (max 3600000 ms). Run exactly this (adjust only the task-id path):

```bash
# ONE foreground Bash tool call with timeout: 3600000
python - <<'EOF'
import json, os, time
from edison_client import EdisonClient

client = EdisonClient(api_key=os.environ["EDISON_PLATFORM_API_KEY"])
task_id = json.load(open("outputs/<...>/_task_id.json"))["task_id"]
while True:
    task = client.get_task(task_id=task_id, verbose=True)
    status = str(task.status)
    print("status:", status, flush=True)
    if status in {"success", "fail", "failed", "cancelled", "error"}:
        break
    time.sleep(240)
EOF
```

Equivalently, run a repo script whose own `while ... time.sleep(...)` loop does the waiting (e.g. `python scripts/explore_case_studies.py stage8-wait`) as a single long-timeout Bash call. Do not post your final comment until results are fetched and committed, or ~45 minutes of wall-clock have elapsed — in which case commit the task-id file and state that a follow-up @claude comment is needed to fetch. If you need to upload files, use analysis query type. See the docs: https://edisonscientific.gitbook.io/edison-cookbook/edison-client. Here is the endpoint you should use: https://api.platform.edisonscientific.com. The API key is `EDISON_PLATFORM_API_KEY`. Don't expose this secret, e.g., by echoing or grepping it. Pass the API key in explicitly:

```
from edison_client import EdisonClient, JobNames
client = EdisonClient(api_key=EDISON_PLATFORM_API_KEY)
```

Whenever you retrieve results (either during the current agent session or during the next session), make sure to fetch and commit all artifacts associated with a trajectory.

If using Edison Analysis, refer to https://docs.edisonscientific.com/edison-client/file-management#upload for instructions on how to upload files. If able to use Context7, to better inform use of EdisonClient, see https://context7.com/future-house/edison-client-docs/llms.txt?tokens=10000

## LaTeX

Install MiKTeX instead of TeXLive to reduce download size and time. In the first installation of MiKTeX, download known required packages based on the LaTeX file itself, and install anything else ad-hoc as needed.

## BYU supercomputer (ORC)

A `@claude-orc` ping (job `claude-orc` in `.github/workflows/claude.yml`) starts a session with an open SSH connection to BYU's Office of Research Computing. The connection was opened before the session started, from a verification code the operator typed in the `byu-rc` approval's comment box or, if that one had expired, posted in the thread. The session has no ORC password, and none is needed.

- Run commands as `ssh orc 'bash -lc "<command>"'`. The login shell (`-lc`) is what puts `sbatch`, `squeue` and `module` on the PATH.
- Check the connection with `ssh -O check orc`. If it is gone, say so in the thread and stop; the operator pings `@claude-orc` again for a new one. Do not try to log in yourself, and do not ask for the password.
- The CrabNet v2 rerun lives in `~/matsci-opt-benchmarks` (a git clone; `git -C ~/matsci-opt-benchmarks pull` to update it) with results in `~/crabnet_rerun`. Drive it with `bash ~/matsci-opt-benchmarks/scripts/crabnet_hyperparameter/byu_rc/orc.sh {setup|manifest|smoke|submit|status} <design>`; see the README next to it. `submit` also resubmits preempted tasks.
- Sessions from different threads can run at once (one per thread). Put each session's branch code and scratch
  work in its own folder, `~/matsci_runs/runs/<thread>-<run id>` (the job's prompt names it), with a worktree
  (`git -C ~/matsci-opt-benchmarks worktree add -q --detach <folder>/repo <commit>`). Leave the shared clone on
  `main`, and don't run two sessions on the same CrabNet design.
- While another run is still pushing to a PR, post the `@claude-orc` ping on its issue instead: the Claude action won't
  start a PR run once commits land after the ping, so a slow approval ends it. Start the ORC session's branch from the
  PR's head and merge it into the PR afterwards.
- To bring results back, `scp orc:crabnet_rerun/<design>/results_v2.csv <path>` and commit them.
- The repository is public and so is this run's log. Keep ORC output in the thread short (counts, job ids, summary tables) and leave out the ORC username and home directory paths.
- Ask before anything that deletes files on ORC or cancels jobs you did not submit in this session.
