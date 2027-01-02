<!-- markdownlint-disable -->
# IMMI Data Descriptor: revision support

Support artifacts for responding to the *Integrating Materials and Manufacturing
Innovation* (IMMI) reviews of the CrabNet hyperparameter Data Descriptor. The revised
manuscript is `../manuscript.tex`; every result in it comes from the version 2 data (a
new CrabNet network for each Matbench fold). The optimizer comparison of Section 4
(Figures 5 to 7, Table 3) is documented in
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
| `manuscript_v0_submitted.tex` (+ `.pdf`) | Submitted version, latexdiff baseline. |
| `manuscript_diff.tex`, `manuscript_diff.pdf` | Tracked changes, submitted vs revision (source and PDF). |
| `make-tracked-changes.sh` | Rebuilds `manuscript_diff.tex` and `manuscript_diff.pdf`. |
| `upload/` | Files for the journal, in one flat folder: the clean manuscript, the manuscript with tracked changes and the response letter as PDF, with their LaTeX sources, the bibliography, the class and style files, and the figures. |
| `make-upload-folder.sh` | Rebuilds `upload/`, compiles each document in a clean copy of it, and keeps the PDFs. |

## Submitting the revision

Manuscript number IMMJ-D-26-00144. Rebuild first (`bash make-tracked-changes.sh && bash
make-upload-folder.sh`), then in Editorial Manager:

1. Open the submission under "Submissions Needing Revision" and choose "Revise Submission".
2. Upload the files in `upload/`, choosing the closest item type the system offers for each:
   - response letter: `response-to-reviewers.pdf` (its source `response-to-reviewers.tex`
     uses `marginals.pdf` and `constraint_duck_test_scorecard.png`, which are not
     manuscript figures);
   - clean revised manuscript: `manuscript.pdf`, with its LaTeX source `manuscript.tex`,
     `manuscript.bbl`, `references.bib`, `sn-jnl.cls`, `sn-mathphys-num.bst` and its eight
     figure files: `histograms_panel.pdf`, `pareto_rawdata.pdf`, `pareto_surrogate.pdf`,
     `fidelity_measured.pdf`, `noise_ablation.pdf`, `optimizer_crabnet_convergence.pdf`,
     `optimizer_comparison.pdf` and `optimizer_crabnet_mf_mo.pdf`;
   - manuscript with tracked changes: `manuscript_diff.pdf` (source `manuscript_diff.tex`
     and `manuscript_diff.bbl`).
3. Enter NSF DMR-1651668 (National Science Foundation, Division of Materials Research) in
   the Funding Information field. There are no other funders. The response letter says
   this field is filled in.
4. Give the data availability as the version 3 Zenodo record once it is published (it adds the
   paired runs and the surrogate used in the article; replace `\vthreedoi` in `manuscript.tex`),
   or else the version 2 record,
   [10.5281/zenodo.25814761](https://doi.org/10.5281/zenodo.25814761), if the form asks.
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

## Common tasks

Compile the point-by-point response (standalone, 9 pages):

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

Assemble the upload folder and check that each document compiles on its own:

```
bash make-upload-folder.sh
```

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
