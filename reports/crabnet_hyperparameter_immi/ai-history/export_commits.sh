#!/usr/bin/env bash
# Export every commit on every branch of the repository, with its AI trailers
# and whether it is in the history of main or of the revision branch of the
# IMMI paper (copilot/rework-crabnet-benchmark-paper, PR #54), and how many of
# the files it changes belong to the paper, its data or its code (paper_files:
# paths under reports/crabnet_hyperparameter*, scripts/crabnet_hyperparameter/,
# src/matsci_opt_benchmarks/crabnet_hyperparameter/, data/processed/crabnet_hyperparameter/
# or notebooks/crabnet_hyperparameter/), to data/commits.tsv. The build reads
# that file, so it does not need the mirror.
#
# Adapted from jmi/ai-history/export_commits.sh of
# vertical-cloud-lab/tensegrity-optimization at bf2923f (see README.md).
#
# Usage: bash reports/crabnet_hyperparameter_immi/ai-history/export_commits.sh /tmp/mirror \
#          reports/crabnet_hyperparameter_immi/ai-history/data/commits.tsv
# where /tmp/mirror is a blobless clone (commits and trees only):
#   git clone --filter=blob:none --no-checkout \
#     https://github.com/sparks-baird/matsci-opt-benchmarks /tmp/mirror
set -euo pipefail
mirror="$1"
out="$2"
tmp="$(mktemp -d)"
git -C "$mirror" fetch --quiet origin '+refs/heads/*:refs/remotes/origin/*' || true
git -C "$mirror" rev-list origin/main > "$tmp/main"
git -C "$mirror" rev-list origin/copilot/rework-crabnet-benchmark-paper > "$tmp/ms"
git -C "$mirror" log --remotes --format='C %H' --name-only > "$tmp/files"
{
  printf 'sha\tauthor_date\tauthor\tcommitter\tsubject\tcoauthor_names\ton_main\ton_manuscript\tpaper_files\n'
  git -C "$mirror" log --remotes --format='%H%x1f%aI%x1f%an%x1f%cn%x1f%s%x1f%(trailers:key=Co-authored-by,valueonly,separator=%x3b)%x1e' \
    | python3 -I -c '
import re, sys
main = set(open(sys.argv[1]).read().split())
ms = set(open(sys.argv[2]).read().split())
paper = re.compile(r"^(reports/crabnet_hyperparameter|scripts/crabnet_hyperparameter/|src/matsci_opt_benchmarks/crabnet_hyperparameter/|data/processed/crabnet_hyperparameter/|notebooks/crabnet_hyperparameter/)")
nfiles, cur = {}, None
for line in open(sys.argv[3]).read().split("\n"):
    if line.startswith("C "):
        cur = line[2:].strip()
        nfiles.setdefault(cur, 0)
    elif line.strip() and cur and paper.match(line.strip()):
        nfiles[cur] += 1
seen = set()
for rec in sys.stdin.read().split("\x1e"):
    rec = rec.strip("\n")
    if not rec:
        continue
    sha, date, author, committer, subject, co = rec.split("\x1f")
    if sha in seen:
        continue
    seen.add(sha)
    clean = lambda s: s.replace("\t", " ").replace("\n", " ")
    # names only: drop the e-mail address of each co-author trailer
    co = ";".join(re.sub(r"\s*<[^>]*>", "", c).strip() for c in co.split(";") if c.strip())
    print("\t".join([sha, date, clean(author), clean(committer), clean(subject), clean(co),
                     str(int(sha in main)), str(int(sha in ms)), str(nfiles.get(sha, 0))]))
' "$tmp/main" "$tmp/ms" "$tmp/files"
} > "$out"
rm -rf "$tmp"
nb=$(git -C "$mirror" branch -r --format='%(refname:short)' | grep -v -c -E '^origin$|/HEAD$')
printf '{"branches": %s, "exported": "%s"}\n' "$nb" "$(date -u +%Y-%m-%d)" > "$(dirname "$out")/commits-meta.json"
echo "$(($(wc -l < "$out") - 1)) commits on $nb branches written to $out"

# Who committed to the paper's main files on the revision branch, for Section 1 and the
# AI-use statements: file group, commit author, number of commits, first and last date.
pf="$(dirname "$out")/paper-file-commits.tsv"
{
  printf 'files\tauthor\tcommits\tfirst\tlast\n'
  for spec in "manuscript:reports/crabnet_hyperparameter_immi/manuscript.tex" \
              "response letter:reports/crabnet_hyperparameter_immi/revision/response-to-reviewers.tex" \
              "figures:reports/crabnet_hyperparameter_immi/figures" \
              "analysis scripts:scripts/crabnet_hyperparameter"; do
    name=${spec%%:*}; path=${spec#*:}
    git -C "$mirror" log --date=short --format='%ad%x1f%an%x1f%(trailers:key=Co-Authored-By,valueonly,separator=;)' \
        origin/copilot/rework-crabnet-benchmark-paper -- "$path" \
      | awk -F'\x1f' -v n="$name" '{a=$2; if (a !~ /\[bot\]$/ && $3 ~ /Claude/) a=a " (local Claude Code session)";
          c[a]++; if (!(a in lo) || $1 < lo[a]) lo[a]=$1; if (!(a in hi) || $1 > hi[a]) hi[a]=$1}
          END {for (a in c) print n "\t" a "\t" c[a] "\t" lo[a] "\t" hi[a]}' | sort -t$'\t' -k3,3nr
  done
} > "$pf"
echo "commit authors of the paper's main files written to $pf"
