# RW-IFRVFL experiments and results

[Download the complete code and results](r3-code-results.zip) or view the tables below. The training and evaluation code at [3e9b866](https://github.com/khurshidKhan2111/r3/tree/3e9b86678088e4272ef78d47972a8bafe6f9d660) remains unchanged. The download includes fold scores, search settings, run identifiers, statistical comparisons, scripts and plots.

## Results at a glance

| File | What it contains |
| --- | --- |
| [Matched accuracy](matched_accuracy_pct.csv) | 29 procedures. Clean scores cover 14 datasets. Feature and label noise scores use the five common historical datasets. High is the mean at 30% and 40% label noise. |
| [Three-method comparison](followup_14.csv) | Accuracy across all 14 datasets for the three follow-up procedures. The last two columns show high-noise macro F1 and AUC. |
| [Reversal diagnostics](correction_comparison.csv) | Paired consensus and refined ensemble results. Precision is defined on 13 datasets. The other endpoints use all 14. |
| [Net change in disagreement](net_change_pp.csv) | Exploratory reduction in disagreement with pre-corruption targets at 30% and 40% noise, in percentage points. Positive values indicate fewer disagreements. |

On the five shared high-noise datasets the original classifier averaged 81.136% accuracy and the fixed half-trust procedure averaged 81.129%. Among the three procedures with full 14-dataset noise coverage, the refined ensemble averaged 79.38% accuracy, consensus 78.75% and weighted deep 75.79%. These scopes differ. Each dataset receives equal weight within a scope.

The two ensembles were tuned separately. Reversal precision was 71.32% for consensus and 52.65% for the refined ensemble. A training row can appear in multiple members and folds. The counts describe decisions relative to synthetic flips. They cannot establish the true status of a disputed annotation. Net change = 100 × (restored flips − wrong reversals) / training appearances. This descriptive analysis was added after inspection of earlier results.

## Reproduce the outputs

Extract the ZIP. In the r3-code-results directory, use Python 3.13 or a compatible environment with the supplied reporting dependencies. Run the commands below using normal Python with assertions enabled.

    python -m pip install -r requirements.txt
    python report.py
    python check_numbers.py
    python decision-analysis/audit.py

These scripts read archived scores and regenerate the tables, aggregate diagnostics and plots without training. The archive contains the following directories.

- results holds the primary folds, settings and provenance, plus matched-comparison, replay and earlier-summaries. The replay holds parameters fixed. The retuned keep-target method is a different control.
- decision-analysis contains the post hoc comparisons and their inputs' digests.
- generated holds result tables and plots. CSV outputs are numeric summaries, with TeX markup in some headings. The report script also writes table fragments and vector plots.
- experiment-overlay holds the final Python implementations and saved benchmark splits. Use the pinned upstream checkout and original workflow files for data and training dependencies. The first prototypes are preserved separately in initial-prototypes. They were adapted before evaluation.
- SHA256SUMS.txt lists file digests before regeneration. The upstream verification script takes the path to an unmodified copy of the pinned data and code archive.

## Run provenance

| GitHub Actions run | Coverage |
| --- | --- |
| [50821677894](https://github.com/khurshidKhan2111/r3/actions/runs/50821677894) | 1,950 edRVFL and edRVFL-FIS folds |
| [50826785583](https://github.com/khurshidKhan2111/r3/actions/runs/50826785583) | 16,250 folds including 7,800 original, 1,950 reused and 6,500 additional rows |
| [50857734949](https://github.com/khurshidKhan2111/r3/actions/runs/50857734949) | 4,620 primary folds for the three later methods |

The earlier controls comprise 15,200 separate rows. Clean seed files include the primary initialization. The case study is excluded from the cross-dataset comparisons. The two organism groups coincide with the supplied class labels, so the example cannot support a claim of biological generalization.

See the [original source and data](https://github.com/raosahab1212/RW_IFRVFL/tree/a8208c51fd3f4ac45302d53582f0526abb30f3da), [edRVFL](https://doi.org/10.1016/j.patcog.2021.107978), [edRVFL-FIS](https://doi.org/10.1109/TFUZZ.2024.3411614), [experiment descriptions](https://github.com/khurshidKhan2111/r3/blob/3e9b86678088e4272ef78d47972a8bafe6f9d660/EXPERIMENTS.md) and [three-method protocol](https://github.com/khurshidKhan2111/r3/blob/3e9b86678088e4272ef78d47972a8bafe6f9d660/FOCUS.md). The archive retains the original edRVFL attribution and source links. Python translations may differ numerically from MATLAB.

Archive SHA-256 digest

    bc77be262c6891bd598b684c5a1b6a291d8a109fbd177a19d8e5d36d82c692dc
