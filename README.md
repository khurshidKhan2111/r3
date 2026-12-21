# Ensemble deep RVFL experiments

This repository runs edRVFL, edRVFL-FIS-K and edRVFL-FIS-C with the [RW-IFRVFL protocol and data](https://github.com/raosahab1212/RW_IFRVFL/tree/a8208c51fd3f4ac45302d53582f0526abb30f3da). The workflow checks out this exact revision in base/ and copies the Python files here over it. models.py adds the estimators and evaluate.py raises errors on failed inner fits for these models.

## Evaluation

The 20 jobs share 1,950 distinct outer-fold tasks. Each job runs four single-threaded workers. The evaluation covers 14 clean benchmarks, the halophilic case study and five datasets at five levels each of training label and feature noise. Saved ten-fold splits, fold-local preprocessing, seed 42 and clean outer tests are shared. Select by inner macro-F1 with five folds, or three on a stratified 5,000-row subset when the outer training fold exceeds 5,000 rows. Retune for every corruption level. Refit on the full outer training fold.

The common search samples 30 settings per model. Depth is 3, 5 or 7, width is 128, 256 or 512 and C ranges over powers of two from -6 through 12 in steps of 3. Plain edRVFL selects SELU, ReLU or sigmoid and averages layer softmax scores. FIS uses sigmoid, 5 to 20 rules in increments of 5 and majority voting. ROC-AUC uses the positive class vote fraction for FIS. Random streams and clustering implementations differ from MATLAB. The tests check the layer equations independently in Python.

Run **Phase 1 experiments** from Actions. The initial workflow commit also starts the run. The verification job checks every task key and produces the **phase1-results** artifact with all folds, 195 ten-fold summaries, search candidates and provenance. No result files are committed to the source branch.

## Sources

- Shi et al. (2021), [Random vector functional link neural network based ensemble deep learning](https://doi.org/10.1016/j.patcog.2021.107978). See the [authors' archive](https://github.com/P-N-Suganthan/CODES) and edRVFL-notice.txt.
- Sajid et al. (2025), [Ensemble Deep Random Vector Functional Link Neural Network Based on Fuzzy Inference System](https://doi.org/10.1109/TFUZZ.2024.3411614). See the [MATLAB reference](https://github.com/mtanveer1/edRVFL-FIS/tree/5fa96e3a36815daa287b3994089ace99fd986876).
