# Revision experiments

The revision workflow queues the following jobs on the same ten outer folds and corruption settings as Phase 1. Each training job calls evaluate.run_outer on data from the pinned upstream commit. It evaluates 30 candidates per model by mean inner macro-F1 and refits on the full outer training fold. The original seeds, fold-local preprocessing and noise rules apply. The public comparison uses all outcomes.

## Reuse and new work

* Reuse all 7,800 comparable upstream folds for 12 models, and all 1,950 folds in the verified phase1-results artifact from run 50821677894. Download the artifact using read-only access. Reject incomplete or duplicate task sets. Do not substitute Windows pilot results.
* Run 650 configurations of dataset, outer fold and noise per new estimator. There are seven added comparison methods and three controls. The 6,500 new outer results and 9,750 old ones yield 16,250 distinct rows. Each source is marked.
* Preserve 15,200 archived ablation and sensitivity rows separately. Keep the earlier local matched-target replay separate from the newly tuned keep-target control.
* Use the stored clean-fold settings for the ten methods listed in pipeline.STABLE. Add initializations 0, 1, 2 and 3 to seed 42, without retuning. Summarize variability among five ten-fold means for each dataset. The sensitivity question is initialization under fixed settings.
* Reconstruct the old and refined RW decisions on the five noise datasets at 0%, 5%, 10%, 20%, 30% and 40%. Report injected and unflipped counts, correction errors, clean and noisy neighbourhood statistics, reversal and recall by class, and eligibility at alpha above 0.5. The idealized recall substitutes the expected neighbourhood disagreement 1 minus the noise fraction while holding observed Gaussian similarity fixed. Reference labels are only used to simulate and audit corruption. Missing precision denotes no reversals. Missing recall denotes no injected flips.

## Model choices

The three supplied prototype architectures were adapted to use the signed targets and absolute weights from the upstream score, with the same bandwidth definition. The source prototypes are unchanged locally. The ensemble draws ten stratified members per candidate, uses random feature subsets and out-of-bag voting weights. The autoencoder and 1D CNN use input-space reliability. CNN filters are trained by backpropagation for 8 or 16 epochs with two or four filters per layer. Column order is inherited from the preprocessor and does not necessarily have spatial meaning. These are exploratory variants. Report them separately from the published baselines.

The kNN control applies one simultaneous majority relabelling pass over training neighbours excluding self, then fits plain RVFL. The IF-edRVFL reproduction follows [Sajid et al.](https://arxiv.org/abs/2608.10007), equations 11–18, using sigmoid, Gaussian kernel, kernel-space radius search, a 1e-6 radius safeguard and majority voting. The authors' implementation was unavailable. Use the term equation-based reproduction. The Gaussian bandwidth, radius, C, depth and width are sampled under the shared budget.

[TabM](https://github.com/yandex-research/tabm) uses eight heads with mean probabilities. The MLP uses [generalized cross entropy](https://proceedings.neurips.cc/paper_files/paper/2018/hash/f2925f97bc13ad2852a7a551802feea0-Abstract.html). Both use AdamW and fixed candidate epoch counts of 20 or 40. No outer labels determine stopping. The active search lists are saved in search.json.

The keep-target variant retains absolute weights without changing targets. The unscaled variant substitutes Gaussian similarity for the scaled membership in the signed score. Both use the original search space. The fine grid retains 0, 0.5 and 1 and covers 0.55 through 0.90 in steps of 0.05. It cycles over randomized trust levels within the same 30 trials. The original result remains the primary comparator.

## Interpretation

The main ranking compares 22 models including the seven new competitors and excluding three ablations. For each experiment and metric, average by dataset before computing ranks, Friedman and paired two-sided Wilcoxon tests against RW-IFRVFL. Ties are excluded from signed ranks. Apply Holm adjustment within each experiment and metric. Positive differences favor RW-IFRVFL. Percentile intervals use 10,000 paired dataset resamples. The two noise experiments cover only five independent datasets each. Interpret them descriptively. Timings from different runner hardware cannot establish speedups. The separate case study is excluded from cross-dataset tests.

The final artifact is revision-results. To resume after a failed job, use GitHub's failed-job retry for the same run and retain its successful artifacts. The workflow does not commit results to the repository.
