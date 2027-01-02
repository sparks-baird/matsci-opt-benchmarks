<!-- markdownlint-disable -->
# IMMI Data Descriptor: revision support

Support artifacts for responding to the *Integrating Materials and Manufacturing
Innovation* (IMMI) reviews of the CrabNet hyperparameter Data Descriptor. The revised
manuscript is `../manuscript.tex`; every result in it comes from the version 2 data (a
new CrabNet network for each Matbench fold). The optimizer comparison of Section 4
(Figures 5 to 7, Table 4) is documented in
[`optimizer_comparison/`](./optimizer_comparison/README.md).

## Start here

1. **[`author-questions.md`](./author-questions.md)**: the author decisions that
   shaped the revision (multiple-choice / multi-select with recommendations, plus a
   direct GitHub edit link at the top).
2. **[`review-response-plan.md`](./review-response-plan.md)**: the master plan, with
   cross-cutting themes (T1 to T13), a point-by-point matrix for the Editor and all
   three reviewers, the Pareto/correlation analysis, and the data-discrepancy
   audit.
3. **[`edison-rubber-duck.md`](./edison-rubber-duck.md)**: an independent
   literature critique of the plan (verdict table, ready-to-adapt wording, and a
   referenced reading list). Verbatim transcript in
   [`edison-rubber-duck-transcript.md`](./edison-rubber-duck-transcript.md).

## Claims checked by `fill.py`

`optimizer_comparison/tools/fill.py` checks the qualitative claims of the manuscript and the
response against the results and prints "claim no longer holds" for any that fail. On the final
campaigns (480, 200 and 100, all complete), three claims failed. They have been reworded in the
manuscript, the response, the templates and the checks of `fill.py` (gains paired by seed over 20
seeds, 95% bootstrap intervals; files in `optimizer_comparison/results/`):

1. **Separation** (`separation.csv`). Was: CrabNet separates the strategies less sharply than
   every Olympus benchmark. Now: about as sharply as the least sharp of them. Epsilon squared is
   0.573 for CrabNet, against Branin 0.563, Suzuki-i 0.569, HPLC 0.588, Styblinski-Tang 0.618,
   OER plate 0.670, fullerenes 0.684 and Levy 0.706.
2. **Effect of the measured noise** (`noise_effect.csv`). Was: it does not significantly change
   the best point found. Now: it lowers the gain of Ax by 0.085 (0.018 to 0.159) and of Ax with
   SAASBO by 0.125 (0.052 to 0.204); for the genetic algorithm (0.048, -0.001 to 0.097) and BoFire
   (0.032, -0.070 to 0.124) the intervals include 0. Since the surrogate overstates the run-to-run
   noise at full fidelity (Section 2.5), the effect of the real noise is probably smaller.
3. **SAASBO against BoFire** (`saasbo_check.csv`). Was: SAASBO beats BoFire and random search.
   Now: it beats random search (+0.275, 0.193 to 0.359) but not clearly BoFire with the measured
   noise (+0.026, -0.058 to 0.108; ahead on 10 of 20 seeds). Without noise it does beat BoFire
   (+0.118, 0.014 to 0.222).

Two more sentences were reworded after reading Section 4. "Smallest where the MAE is lowest" became
"about as large near the optimum as elsewhere": the surrogate's noise has a root-mean-square of
0.011 eV among the best tenth of the points sampled by random search and the space-filling designs
against 0.010 eV overall, and the paired runs at full fidelity have a median standard deviation
between repeats of 0.0045 eV for the good sets and 0.0046 eV for the random sets
(`paired_fidelity/measured.json`, the 4,500 A100 runs). In the deposited runs with `train_frac` of
at least 0.8, the median standard deviation between repeats is 0.0056 eV for the best tenth of sets
and 0.0058 eV for all of them. "A constant-noise stand-in would overstate the effect of noise" was
dropped: constant noise costs the model-based strategies 0.086 of gain on average against 0.081 for
the measured noise, and paired by seed no strategy's difference between the two kinds of noise
excludes 0 (`noise_effect.csv`, baseline `gauss`).

## Versions

| Version | Where | Notes |
|---------|-------|-------|
| Submitted to IMMI | `original_submission/CrabNet_Hyperparameters_IMMI_submission.docx`, transcribed to `manuscript_v0_submitted.tex` (+ `.pdf`) | The version the reviewers read: "contrived constraint" text and the SHAP Figure 6 (`../figures/submitted/`). This is the latexdiff baseline. |
| Xavier's edits (commit 79e44be) | `../../../CrabNet_Hyperparameters.docx`, text snapshot in `original_submission/xavier_edits_79e44be.md` | CrabNet / Matbench / Ax primers and constraint justification; merged into `../manuscript.tex` with his wording kept. Diff his next version against this snapshot. |
| Revision | `../manuscript.tex` (+ `.pdf`) | Current revised manuscript, on the version 2 data. |
| Original Data in Brief | `manuscript_original_dib.tex` | Earlier venue, kept for reference. |

## File index

| File | Purpose |
|------|---------|
| `author-questions.md` | Author decisions (answered). |
| `review-response-plan.md` | Master plan / point-by-point matrix. |
| `edison-rubber-duck.md`, `edison-rubber-duck-transcript.md` | Independent literature critique of the plan. |
| `edison/` | Edison query for the small-proxy to full-scale tuning reference (muP; FABOLAS). |
| `new_refs_staging.bib` | Verified BibTeX entries merged into `../references.bib`. |
| `analysis/` | JSON/CSV numbers behind the figures (data checks, Pareto fronts, fidelity, noise ablation, marginals, surrogate held-out accuracy, optimizer comparison). |
| `paired_fidelity/` | Paired runs at `train_frac` = 1/9, 1/3 and 1: the surrogate selection rule (`selection_rule.md`, written before the analysis) and its result on the 3,996 runs finished when it was applied (`selection_result.json`), the measured correlations, noise ceilings and cost ratios on the 4,500 A100 runs (`measured.json`, `set_means.csv`), every result on the A100 and on CPUs (`paired_runs_all.csv.gz`), and the comparison of the candidate surrogates with the runs (`surrogate_comparison.json` on the 4,500 A100 runs, `surrogate_comparison_4252.json` on the earlier mix of 4,252 CPU and A100 runs, `surrogate_curves.csv`). Made with `scripts/crabnet_hyperparameter/paired_fidelity.py`. |
| `response-to-reviewers.tex` (+ `.pdf`) | Point-by-point response to the editor and the three reviewers. |
| `../supplementary.tex` (+ `.pdf`) | Supplementary Information (IMMI electronic supplementary material): S-numbered sections, figures, tables and equations, cross-referenced with the manuscript through `xr-hyper`. |
| `../make_si.py`, `../si/` | Writes every table, figure and number of the Supplementary Information into `../si/` from committed and deposited files (usage in its header). |
| `../ai-history/` | Part 2 of the supplementary PDF: the history of the AI prompts and posted outputs, built from HTML (its own README), and the AI-use statements of Section 2.6, the declaration, the acknowledgment and SI Section S-12. |
| `../make_esm.py`, `../ESM_1.pdf` | Joins Part 1 (`../supplementary.pdf`) and Part 2 (`../ai-history/ai-history.pdf`) into the one supplementary PDF, with one contents list, continuous page numbers and working links. |
| `../ESM_1_reviews_omitted.pdf` | The same supplementary PDF with Part 2 built with `REVIEWS=omit`: the editor's and reviewers' comments that prompts and outputs quote are replaced by notes that point to the response letter, and Part 2 and S-12 link to the companion file of that build. Not in `upload/` (see "Submitting the revision"). |
| `analysis/heldout_cluster/` | Held-out error of the three candidate surrogates with near neighbors kept out of training (`scripts/crabnet_hyperparameter/heldout_by_cluster.py`): the 400 k-means clusters of the sets, per-run predictions, the buffer check and `summary.json`; the same model with scikit-learn's default tree size and 300 iterations, with and without the monotone constraints (`set/`, `cluster/`, `paired/`), the ten candidates of the original settings search scored by cluster (`search/mae.csv`), and the selection rule with the default models added (`selection_defaults.json`, from `paired_fidelity.py surrogates`). |
| `manuscript_v0_submitted.tex` (+ `.pdf`) | Submitted version, latexdiff baseline. |
| `manuscript_diff.tex`, `manuscript_diff.pdf` | Tracked changes, submitted vs revision (source and PDF). |
| `make-tracked-changes.sh` | Rebuilds `manuscript_diff.tex` and `manuscript_diff.pdf`. |
| `upload/` | Files for the journal, in one flat folder: the clean manuscript, the manuscript with tracked changes and the response letter as PDF, with their LaTeX sources, the bibliography, the class and style files, the figures, and `ESM_1.pdf`. In these sources the references to the Supplementary Information are written as S-numbers, so each compiles without the SI. |
| `make-upload-folder.sh` | Rebuilds `upload/`, compiles each document in a clean copy of it, and keeps the PDFs. |

## Submitting the revision

Manuscript number IMMJ-D-26-00144. The data are in version 3 of the Zenodo record,
[10.5281/zenodo.25887524](https://doi.org/10.5281/zenodo.25887524) (the eight files of version 2,
[10.5281/zenodo.25814761](https://doi.org/10.5281/zenodo.25814761), unchanged, plus the paired runs,
`surrogate_models_hgbr_mono.pkl`, `README_paired_fidelity.md` and `MD5SUMS_paired_fidelity`).
Merge this pull request first: Section 6 and Section 2.5 of the manuscript, and the READMEs of
the Zenodo record, cite scripts and files that are only on this branch until then. The
`upload/` folder is built from the final files; rebuild it only after an edit, in the order
given under "Common tasks" (the SI and `ESM_1.pdf` first, then
`bash make-tracked-changes.sh && bash make-upload-folder.sh`). Before submitting, the authors
still need to confirm the two sentences of the AI statements marked as proposed wording
(Section 2.6 and the declaration of AI use) and decide whether Part 2 keeps the reviewers'
comments in rows S015, S018, S044 and S057 (the default) or points to the response letter instead
(`REVIEWS=omit`, see `../ai-history/README.md`). Both versions are built: `upload/ESM_1.pdf`
keeps the comments and `../ESM_1_reviews_omitted.pdf` leaves them out. The paper, the letter
and the tracked changes are the same for both. To upload the version without the comments,
run `cp ../ESM_1_reviews_omitted.pdf upload/ESM_1.pdf` from this folder before uploading.
IMMI limits Technical Articles, including Data
Descriptors, to 8,000 words and the abstract to 150 to 250 words, without saying what counts.
Sections 1 to 6 with the figure and table captions have 7,905 words (TeXcount, `texcount
-sub=section -nobib manuscript.tex`: text, headings and captions, without inline math), and the
abstract has 235. Then, in Editorial Manager:

1. Open the submission under "Submissions Needing Revision" and choose "Revise Submission".
   Editorial Manager lists Xavier Zaitzeff as the corresponding author, while the manuscript
   marks Sterling Baird; submit from the corresponding author's account, or ask the editorial
   office to change the corresponding author first (the journal accepts this change in a
   revision with the new corresponding author's agreement).
2. Upload the files, choosing the closest item type the system offers for each:

   | Item type | File | Notes |
   |---|---|---|
   | Cover Letter | `reports/crabnet_hyperparameter/cover-letter.docx` | the original cover letter, uploaded as it is (not edited) |
   | Response to Reviewer Comments | `upload/response-to-reviewers.pdf` | the point-by-point response the journal requires |
   | Manuscript | `upload/manuscript.tex` (LaTeX) or `upload/manuscript.pdf` | the clean revised manuscript; if the system builds the PDF from LaTeX, upload `manuscript.tex` here and the files in the next two rows as LaTeX source or supplementary files |
   | LaTeX source files | `upload/manuscript.bbl`, `upload/references.bib`, `upload/sn-jnl.cls`, `upload/sn-mathphys-num.bst` | needed to compile `manuscript.tex` |
   | Figure | `upload/Fig1.pdf` to `upload/Fig7.pdf` (Figures 1 to 7) | vector PDF drawn at the printed width with 7 to 8 pt lettering, named as IMMI asks; `make-upload-folder.sh` copies them from `../figures/` and renames them in `upload/manuscript.tex` and `upload/manuscript_diff.tex` |
   | Supplementary Material | `upload/manuscript_diff.pdf` | the tracked-changes version; the journal asks for it as Supplementary Material. Its source is `manuscript_diff.tex` with `manuscript_diff.bbl` |
   | Supplementary Material | `upload/ESM_1.pdf` | the one supplementary PDF IMMI asks for (all supplementary text, figures and tables, first page "Supplementary Material for:"): Part 1, the technical Supplementary Information, and Part 2, the history of the AI prompts and posted outputs. The companion web page of Part 2 (`ai-history-outputs.html`) is not uploaded, since IMMI lists no HTML type; Part 2 and SI Section S-12 link it at a fixed commit of the repository. For the version without the reviewers' comments, copy `../ESM_1_reviews_omitted.pdf` over this file first (see above) |

   `response-to-reviewers.tex` (with `marginals.pdf` and `constraint_duck_test_scorecard.pdf`,
   which are not manuscript figures) is the source of the letter; upload it only if asked. The
   cover letter is the one from the first submission, unchanged.
3. Enter NSF DMR-1651668 (National Science Foundation, Division of Materials Research) in
   the Funding Information field. There are no other funders. The response letter says
   this field is filled in.
4. If the form asks for data availability, give version 3 of the Zenodo record,
   [10.5281/zenodo.25887524](https://doi.org/10.5281/zenodo.25887524); the manuscript's Data
   availability statement says the same.
5. Compare the PDF that Editorial Manager builds with `upload/manuscript.pdf`, then approve
   and submit.

## Toolchain

The LaTeX + conversion tooling (Debian/Ubuntu):

```
sudo apt-get update
sudo apt-get install -y latexmk latexdiff pandoc libalgorithm-diff-perl \
  texlive-latex-base texlive-latex-recommended texlive-latex-extra \
  texlive-fonts-recommended texlive-science
```

MiKTeX works as well (used for the January 2027 build, Ubuntu 26.04). It installs missing
LaTeX packages on first use:

```
sudo curl -fsSL https://miktex.org/download/key -o /usr/share/keyrings/miktex.asc
echo "deb [signed-by=/usr/share/keyrings/miktex.asc] https://miktex.org/download/ubuntu resolute universe" \
  | sudo tee /etc/apt/sources.list.d/miktex.list
sudo apt-get update && sudo apt-get install -y miktex libalgorithm-diff-perl
sudo miktexsetup --shared=yes finish
sudo initexmf --admin --set-config-value [MPM]AutoInstall=1
sudo miktex --admin packages check-update   # MiKTeX refuses to run until this has been done once
```

## Common tasks

Compile the point-by-point response (standalone, 10 pages):

```
latexmk -pdf response-to-reviewers.tex
```

Produce the tracked-changes (latexdiff) source and PDF. Run from **this** folder;
the script builds inside the manuscript directory so the relative
`\graphicspath` and `\bibliography` resolve:

```
bash make-tracked-changes.sh                      # baseline vs ../manuscript.tex
bash make-tracked-changes.sh OLD.tex NEW.tex      # explicit pair
```

With MiKTeX, install the Type 1 fonts of cm-super first (`miktex packages install cm-super`);
without them, the bullets of the lists in the manuscript and the letter are drawn from a bitmap
(Type 3) font.

Rebuild the Supplementary Information. The manuscript and the SI cite each other through
`xr-hyper`, so each needs the other's `.aux` file: build the manuscript, then the SI, then the
manuscript again (from `reports/crabnet_hyperparameter_immi/`):

```
python make_si.py
latexmk manuscript.tex
pdflatex supplementary.tex && pdflatex supplementary.tex
latexmk -g manuscript.tex
```

The letter also cites the SI (`\externaldocument[si-]{../supplementary}`), so build it after
the SI. Then join the SI (Part 1) and the AI history (Part 2, built by
`../ai-history/make_pdf.sh`) into `ESM_1.pdf`; the script adds Part 2's sections to the SI's
contents list and recompiles the SI until its page count is stable:

```
python make_esm.py
```

Finally, from this folder, rebuild the tracked changes and assemble the upload folder, which
writes the SI's S-numbers into the uploaded sources, copies `ESM_1.pdf`, and checks that each
document compiles on its own:

```
bash make-tracked-changes.sh
bash make-upload-folder.sh
```

The figures are drawn at their printed width (the article's text width, 13.1 cm, or the
letter's and the SI's for their figures), so that the lettering prints at 7 to 8 pt. Each is
redrawn from committed results by its script (paths from the repository root; the Pareto
fronts and the histograms also need the data, as described below and in the script headers):

| Figure | Command |
|---|---|
| 1 | `python scripts/crabnet_hyperparameter/plot_histograms.py` |
| 2, S-8 | `python scripts/crabnet_hyperparameter/plot_pareto_fronts.py --surrogate ...` (below) |
| 3 | `python scripts/crabnet_hyperparameter/paired_fidelity.py figure OUT_DIR FIGURE_STEM` |
| 4 | `MODE=figure python scripts/crabnet_hyperparameter/noise_ablation.py` |
| 5 to 7, S-5 | `python scripts/crabnet_hyperparameter/optimizer_benchmark.py plot RESULTS_DIR FIG_DIR` |
| S-2, letter R1 | `python scripts/crabnet_hyperparameter/plot_constraint_scorecard.py` |
| other SI figures | `python make_si.py` (in `reports/crabnet_hyperparameter_immi/`) |

Regenerate the Pareto-front figures used in the Technical Validation (writes PNG and
vector PDF into `../figures/` and the numbers into `analysis/pareto_summary.json`). The
data default to the version 2 table in `data/processed/crabnet_hyperparameter`; the
surrogate is the monotone gradient boosting model chosen with the paired runs
(`surrogate_models_hgbr_mono.pkl` from the version 3 Zenodo record, or
`scripts/crabnet_hyperparameter/fit_surrogates_v2.py fit hgbr_mono ...`; the version 2 random
forest, `surrogate_models.pkl` from the version 2 Zenodo record
[10.5281/zenodo.25814761](https://doi.org/10.5281/zenodo.25814761), works the same way):

```
python3 ../../../scripts/crabnet_hyperparameter/plot_pareto_fronts.py \
  --surrogate /path/to/surrogate_models_hgbr_mono.pkl
```
