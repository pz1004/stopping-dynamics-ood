# Experiments

This file documents dataset shifts and experimental settings used by
`run_experiments.py`.

## Benchmarks and shifts

### MNIST (images)
- ID data: MNIST digits from OpenML, scaled to [0, 1].
- Train/test split: 20,000 train, 5,000 ID test.
- Far OOD: Fashion-MNIST (5,000 samples).
- Near OOD:
  - `emnist`: EMNIST Letters (5,000 samples).
  - `rotated`: 90-degree rotation of the MNIST test set (5,000 samples).
- EMNIST is fetched from OpenML first; if that alias is unavailable, the code
  falls back to `torchvision.datasets.EMNIST(split="letters")`. Only if both
  sources fail does the code fall back to `rotated`.
- Feature alignment: any OOD set is padded or truncated to match 784 features.

### Covertype (tabular)
- Source: OpenML Covertype (version 3).
- ID classes: 1, 2, 3. Far OOD classes: 4, 5, 6, 7.
- Train/test split: 20,000 train, 5,000 ID test (after class filtering).
- Preprocessing: StandardScaler fit on the training split.
- Far OOD: 5,000 samples from classes 4-7 (scaled with the same scaler).
- Near OOD (`--tabular-near`):
  - `permute`: feature-wise permutation of the ID test set.
  - `noise`: Gaussian noise with per-feature sigma scaled by
    `--tabular-noise-scale` (default 0.5) times the training std.
  - `missing`: random missing entries at rate `--tabular-missing-rate`
    (default 0.1), then median imputation.
  - `subgroup`: subgroup split on feature 0 median; upper half is Near OOD,
    lower half remains ID. Near OOD is subsampled to 5,000.

### HIGGS (tabular)
- Source: OpenML HIGGS (version 1). If download fails, a synthetic 40,000 x 28
  dataset is generated.
- A random 30,000-sample subset is used for splits.
- Train/test split: 20,000 train, 5,000 ID test.
- Preprocessing: median imputation.
- Far OOD: feature-wise permutation of the ID test set.
- Near OOD (`--tabular-near`):
  - `noise`: Gaussian noise with per-feature sigma scaled by
    `--tabular-noise-scale` (default 0.5) times the training std.
  - `missing`: random missing entries at rate `--tabular-missing-rate`
    (default 0.1), then median imputation.
  - `permute`: feature-wise permutation of the ID test set.
  - `subgroup`: subgroup split on feature 0 median; upper half is Near OOD,
    lower half remains ID. Near OOD is subsampled to 5,000.

## Models and lazy inference
- Models:
  - RF: `RandomForestClassifier` with 100 trees.
  - GBM: `GradientBoostingClassifier` with 100 boosting stages.
- Lazy RF defaults:
  - `rf_alpha_stop = 0.95`
  - `rf_t_min = 10`
  - `rf_block_size = 10`
  - `rf_prior = 1.0`
- Lazy GBM defaults:
  - `gbm_gamma = 3.0`
  - `gbm_t_min = 10`
- Sweep defaults:
  - `rf_alpha_stops = [0.80, 0.90, 0.95, 0.98, 0.99]`
  - `gbm_gammas = [1.0, 2.0, 3.0, 4.0, 6.0]`

## Baselines
Baseline suites (see `BASELINE_SUITES` in `run_experiments.py`):

- `core`: MSP, Isolation Forest, Deep Ensemble Variance, RF Ensemble Variance.
- `extended`: core + entropy, margin, NLL-max, kNN distance, Mahalanobis, LOF,
  Leaf-KNN, Deep Ensemble Entropy, Deep Ensemble MI.
- `full`: extended + One-Class SVM, GMM NLL, PCA reconstruction error.

Tabular baselines are disabled for MNIST unless `--baseline-include-mnist` is set.

Default baseline parameters:
- Subsample for heavy baselines: `--baseline-subsample 10000` (set <= 0 to disable).
- kNN distance: `--baseline-knn-k 10`
- Leaf-KNN: `--baseline-leafknn-k 5`
- LOF neighbors: `--baseline-lof-neighbors 35`
- One-Class SVM: `--baseline-ocsvm-nu 0.05`
- GMM components: `--baseline-gmm-components 10`
- PCA variance: `--baseline-pca-var 0.95`
- Deep ensemble: 5 MLPs, `hidden_layer_sizes=(256,128)` for MNIST and
  `(128,64)` for tabular, `max_iter=20`.

## Evaluation protocol
- Metrics: AUROC and FPR@95 (OOD is the positive class).
- Defaults: `--runs 10` with `--n-jobs 16` (capped at 16).
- Paper setting in `main.tex`: 30 runs, single-threaded.
- Operating points (`--operating-points`):
  - `--op-calib-frac 0.5`
  - `--op-id-fprs 0.001 0.01 0.05`
  - `--op-priors 0.001 0.01 0.05 0.1`
  - Cross-OOD Youden transfer enabled by default
    (disable with `--op-no-youden-cross`).
