"""
run_experiments.py - OOD Detection via Early-Stopping Dynamics in Tree Ensembles

This module implements the experimental protocol for evaluating out-of-
distribution (OOD) detection using early-stopping trajectory features from tree
ensemble models. It covers the original MNIST, Covertype, and HIGGS settings as
well as the added Adult Income, Default of Credit Card Clients, and Breast
Cancer Wisconsin tabular benchmarks.
"""

import argparse
import datetime
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import pandas as pd
import numpy as np
import time
import warnings
from typing import Dict, Any, List, Tuple, Callable, Sequence

from scipy.ndimage import rotate
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM
from sklearn.covariance import LedoitWolf
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA

from lazy_evaluation import LazyRFClassifier, LazyGBMClassifier

warnings.filterwarnings("ignore")

TABULAR_BENCHMARKS = ["covertype", "higgs", "adult", "credit_default", "breast_cancer"]
BENCHMARK_CHOICES = ["mnist"] + TABULAR_BENCHMARKS

# =============================================================================
# GLOBAL CONFIGURATION: OOD Detection Method Specifications
# =============================================================================
# Each tuple defines: (display_name, column_name, invert_for_auroc, latency_column)
# - display_name: Human-readable name for tables/plots
# - column_name: DataFrame column storing the OOD score
# - invert_for_auroc: If True, higher score means MORE in-distribution (negate for AUROC)
# - latency_column: Column name for per-sample inference time measurement

OOD_METHOD_SPECS: List[Tuple[str, str, bool, str]] = [
    ("DB_DepthNorm", "lazy_depth_norm", False, "latency_lazy_ms"),
    ("DB_RhoStop", "lazy_rho_stop", True, "latency_lazy_ms"),
    ("DB_Volatility", "lazy_volatility", False, "latency_lazy_ms"),
    ("DB_Flips", "lazy_flips", False, "latency_lazy_ms"),
    ("MaxProb(Lazy)", "lazy_max_prob", True, "latency_lazy_ms"),
    ("MSP", "baseline_msp", True, "latency_base_ms"),
    ("Entropy", "baseline_entropy", False, "latency_base_ms"),
    ("Margin", "baseline_margin", True, "latency_base_ms"),
    ("NLL-Max", "baseline_nllmax", False, "latency_base_ms"),
    ("IsoForest", "baseline_iso", True, "latency_iso_ms"),
    ("LOF", "baseline_lof", False, "latency_lof_ms"),
    ("OCSVM", "baseline_ocsvm", False, "latency_ocsvm_ms"),
    ("KNN_Dist", "baseline_knn_dist", False, "latency_knn_ms"),
    ("Mahalanobis", "baseline_maha", False, "latency_maha_ms"),
    ("GMM_NLL", "baseline_gmm_nll", False, "latency_gmm_ms"),
    ("PCA_Recon", "baseline_pca_recon", False, "latency_pca_ms"),
    ("DeepEnsVar", "baseline_deep_ens_var", False, "latency_deep_ens_ms"),
    ("DeepEnsEntropy", "baseline_deep_ens_entropy", False, "latency_deep_ens_ms"),
    ("DeepEnsMI", "baseline_deep_ens_mi", False, "latency_deep_ens_ms"),
    ("RF_EnsVar", "baseline_ens_var", False, "latency_rf_ensvar_ms"),
    ("LeafKNN", "baseline_leafknn", False, "latency_leafknn_ms"),
]

# -----------------------------------------------------------------------------
# Baseline Suite Definitions
# -----------------------------------------------------------------------------
# Baseline suites allow progressive complexity for experiments:
# - core: Fast, essential baselines (MSP, IsoForest, Ensemble Variance)
# - extended: Adds distance/density methods (kNN, LOF, Mahalanobis, Leaf-KNN)
# - full: Complete suite including computationally expensive methods (OCSVM, GMM, PCA)

BASELINE_SUITE_CORE = {
    "baseline_msp",         # Maximum Softmax Probability (standard baseline)
    "baseline_iso",         # Isolation Forest (anomaly detection)
    "baseline_deep_ens_var", # Deep Ensemble prediction variance
    "baseline_ens_var",     # RF tree-level ensemble variance
}
BASELINE_SUITES = {
    "core": BASELINE_SUITE_CORE,
    "extended": BASELINE_SUITE_CORE
    | {
        "baseline_entropy",       # Predictive entropy
        "baseline_margin",        # Margin between top-2 class probabilities
        "baseline_nllmax",        # Negative log-likelihood of max class
        "baseline_knn_dist",      # k-NN distance in feature space
        "baseline_maha",          # Mahalanobis distance to training mean
        "baseline_lof",           # Local Outlier Factor
        "baseline_leafknn",       # k-NN in tree leaf embedding space
        "baseline_deep_ens_entropy",  # Deep Ensemble predictive entropy
        "baseline_deep_ens_mi",   # Deep Ensemble mutual information
    },
    "full": BASELINE_SUITE_CORE
    | {
        "baseline_entropy",
        "baseline_margin",
        "baseline_nllmax",
        "baseline_knn_dist",
        "baseline_maha",
        "baseline_lof",
        "baseline_leafknn",
        "baseline_deep_ens_entropy",
        "baseline_deep_ens_mi",
        "baseline_ocsvm",         # One-Class SVM (computationally expensive)
        "baseline_gmm_nll",       # GMM negative log-likelihood
        "baseline_pca_recon",     # PCA reconstruction error
    },
}

# Baselines that require feature-space computations (disabled on high-dim MNIST by default)
BASELINE_TABULAR_METHODS = {
    "baseline_knn_dist",
    "baseline_maha",
    "baseline_lof",
    "baseline_ocsvm",
    "baseline_gmm_nll",
    "baseline_pca_recon",
}

# Maps baseline method keys to their latency measurement column names
BASELINE_LATENCY_MAP = {
    "baseline_iso": "latency_iso_ms",
    "baseline_deep_ens_var": "latency_deep_ens_ms",
    "baseline_deep_ens_entropy": "latency_deep_ens_ms",
    "baseline_deep_ens_mi": "latency_deep_ens_ms",
    "baseline_lof": "latency_lof_ms",
    "baseline_ocsvm": "latency_ocsvm_ms",
    "baseline_knn_dist": "latency_knn_ms",
    "baseline_maha": "latency_maha_ms",
    "baseline_leafknn": "latency_leafknn_ms",
    "baseline_gmm_nll": "latency_gmm_ms",
    "baseline_pca_recon": "latency_pca_ms",
}

# Methods that share Deep Ensemble infrastructure (trained once, scored multiple ways)
DEEP_ENSEMBLE_KEYS = {"baseline_deep_ens_var", "baseline_deep_ens_entropy", "baseline_deep_ens_mi"}

# Maximum parallel jobs to avoid overwhelming the system
DEFAULT_N_JOBS_CAP = 16


def _baseline_suite_methods(suite: str) -> set[str]:
    """Returns the set of baseline method keys for a given suite name."""
    if suite not in BASELINE_SUITES:
        raise ValueError(f"Unknown baseline suite '{suite}'. Choose from {sorted(BASELINE_SUITES)}.")
    return set(BASELINE_SUITES[suite])


def _resolve_n_jobs(n_jobs: int, cap: int = DEFAULT_N_JOBS_CAP) -> int:
    """Resolves n_jobs parameter with safety bounds to prevent resource exhaustion."""
    try:
        n_jobs = int(n_jobs)
    except (TypeError, ValueError):
        return cap
    if n_jobs < 1:
        return cap
    return min(n_jobs, cap)


# =============================================================================
# SECTION 0: Metrics & Reporting Utilities
# =============================================================================
# Core functions for computing OOD detection metrics (AUROC, FPR@95%TPR) and
# aggregating results across experimental runs.

def fpr_at_tpr(y_true: np.ndarray, y_score: np.ndarray, tpr_level: float = 0.95) -> float:
    """
    Calculate False Positive Rate at a specified True Positive Rate threshold.

    This metric (FPR@95%TPR) measures the false alarm rate when detecting 95% of
    OOD samples, providing a deployment-relevant evaluation at a fixed recall level.

    Args:
        y_true: Binary labels (0=ID, 1=OOD)
        y_score: OOD scores (higher = more likely OOD)
        tpr_level: Target true positive rate (default 0.95)

    Returns:
        FPR at the specified TPR level, or NaN if threshold cannot be achieved.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    if np.all(tpr < tpr_level):
        return np.nan
    return float(np.min(fpr[tpr >= tpr_level]))


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Calculate AUROC with graceful error handling for edge cases.

    Returns NaN when AUROC computation fails (e.g., single-class data,
    all identical scores, or numerical issues).
    """
    try:
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return np.nan


def compute_ood_metrics(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute AUROC and FPR@95%TPR for all OOD detection methods.

    Processes instance-level results from a single run, computing metrics for
    each (benchmark, model, OOD_type, method) combination. Handles score inversion
    for methods where higher scores indicate in-distribution samples.

    Args:
        results_df: DataFrame with columns for each OOD score method, data_type,
                   and is_ood labels.

    Returns:
        DataFrame with one row per (run, benchmark, model, ood_type, method) with
        columns: auroc, fpr95, latency_ms_per_instance, n_samples.
    """
    group_cols = ["run_id", "run_seed", "benchmark", "model", "mnist_near_ood"]
    rows = []

    for keys, group in results_df.groupby(group_cols, dropna=False):
        for ood_type in ("Far_OOD", "Near_OOD"):
            pair = group[group["data_type"].isin(("ID", ood_type))]
            if pair.empty or len(np.unique(pair["is_ood"])) < 2:
                continue
            
            y_true = pair["is_ood"].to_numpy()
            for method_name, score_col, invert, latency_col in OOD_METHOD_SPECS:
                if (method_name == "RF_EnsVar" and keys[3] != "RF") or (score_col not in pair.columns):
                    continue

                score = pair[score_col].to_numpy(dtype=float)
                if invert:
                    score = -score
                valid = np.isfinite(score)
                if valid.sum() < 2:
                    continue
                y_true_valid = y_true[valid]
                if len(np.unique(y_true_valid)) < 2:
                    continue
                score = score[valid]

                auroc = safe_auroc(y_true_valid, score)
                fpr95 = fpr_at_tpr(y_true_valid, score) if np.isfinite(auroc) else np.nan
                latency = np.nanmean(pair[latency_col]) if latency_col in pair.columns else np.nan

                row = dict(zip(group_cols, keys))
                row.update({
                    "ood_type": ood_type, "method": method_name, "auroc": auroc,
                    "fpr95": fpr95, "latency_ms_per_instance": latency, "n_samples": len(pair)
                })
                rows.append(row)
    return pd.DataFrame(rows)

def _add_ci95(summary: pd.DataFrame, mean_col: str, std_col: str, n_col: str, out_col: str) -> pd.DataFrame:
    """Add 95% confidence interval column based on standard error of the mean."""
    n = summary[n_col].clip(lower=1).astype(float)
    summary[out_col] = 1.96 * (summary[std_col].fillna(0.0) / np.sqrt(n))
    return summary


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write dictionary to JSON file with consistent formatting."""
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


@dataclass(frozen=True)
class LazyParams:
    """
    Hyperparameters for lazy/early-stopping inference in tree ensembles.

    Attributes:
        rf_alpha_stop: Confidence threshold for LazyRF early stopping (0.0-1.0).
                       Higher values require more confidence before stopping.
        rf_t_min: Minimum number of trees to evaluate before considering early stop.
        rf_block_size: Number of trees to evaluate per iteration (block processing).
        rf_prior: Prior pseudo-count for Bayesian confidence estimation.
        gbm_t_min: Minimum boosting rounds before considering early stop for GBM.
        gbm_gamma: Margin multiplier for GBM stopping criterion (higher = stricter).
        gbm_check_every: Number of GBM stages between stopping checks.
    """
    rf_alpha_stop: float = 0.95
    rf_t_min: int = 10
    rf_block_size: int = 10
    rf_prior: float = 1.0
    gbm_t_min: int = 10
    gbm_gamma: float = 3.0
    gbm_check_every: int = 1


@dataclass(frozen=True)
class BaselineConfig:
    """
    Configuration for baseline OOD detection methods.

    Attributes:
        suite: Which baseline suite to use ('core', 'extended', 'full').
        subsample: Max samples for computationally expensive baselines (kNN, LOF, etc.).
        knn_k: Number of neighbors for k-NN distance baseline.
        leafknn_k: Number of neighbors for Leaf-KNN (tree embedding space).
        lof_neighbors: Neighborhood size for Local Outlier Factor.
        ocsvm_nu: Upper bound on fraction of outliers for One-Class SVM.
        gmm_components: Number of mixture components for GMM baseline.
        pca_variance: Explained variance ratio (<=1.0) or n_components (>1) for PCA.
        include_mnist: Whether to enable tabular baselines on MNIST (slow, 784 dims).
    """
    suite: str = "extended"
    subsample: int = 10000
    knn_k: int = 10
    leafknn_k: int = 5
    lof_neighbors: int = 35
    ocsvm_nu: float = 0.05
    gmm_components: int = 10
    pca_variance: float = 0.95
    include_mnist: bool = False


@dataclass(frozen=True)
class FusionAblationConfig:
    """
    Configuration for held-out fusion and dynamic-feature ablation experiments.

    Attributes:
        train_frac: Fraction of ID/OOD pair used to train the fusion model.
        max_iter: Maximum iterations for logistic regression fusion models.
    """
    train_frac: float = 0.5
    max_iter: int = 1000


def _normalize_optional_depths(depth_values: List[int]) -> List[int | None]:
    """Convert non-positive depth markers to None while preserving order."""
    if not depth_values:
        return [None]
    normalized: List[int | None] = []
    seen = set()
    for raw_value in depth_values:
        depth = None if int(raw_value) <= 0 else int(raw_value)
        key = -1 if depth is None else depth
        if key in seen:
            continue
        normalized.append(depth)
        seen.add(key)
    return normalized


def _make_outdir(outdir: str | None, timestamp: str, bundle: bool = True) -> Path:
    """Create and return output directory path, creating parent directories as needed."""
    if outdir is None:
        if bundle:
            base = Path("outputs") / f"phase2_{timestamp}"
        else:
            base = Path(".")
    else:
        base = Path(outdir)
    base.mkdir(parents=True, exist_ok=True)
    return base

def _cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """
    Calculate Cohen's d effect size between two distributions.

    Positive values indicate y > x (OOD has higher scores than ID).
    Used to quantify separation strength beyond statistical significance.
    """
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return np.nan
    vx = np.var(x, ddof=1)
    vy = np.var(y, ddof=1)
    pooled = np.sqrt(((len(x) - 1) * vx + (len(y) - 1) * vy) / max(len(x) + len(y) - 2, 1))
    if pooled == 0 or not np.isfinite(pooled):
        return np.nan
    return float((np.mean(y) - np.mean(x)) / pooled)

def _safe_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    train_size: int,
    test_size: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Train/test split with automatic size adjustment for small datasets.

    If the dataset is smaller than requested sizes, proportionally reduces
    the split while maintaining at least 1 sample in test set.
    """
    n = len(X)
    if n <= 1:
        return X, np.empty((0,) + X.shape[1:]), y, np.empty((0,), dtype=y.dtype)
    if n < (train_size + test_size):
        test_size = max(1, int(0.2 * n))
        train_size = n - test_size
    stratify = y if (y is not None and len(np.unique(y)) > 1) else None
    return train_test_split(
        X,
        y,
        train_size=train_size,
        test_size=test_size,
        stratify=stratify,
        random_state=seed,
    )


def _sample_subset(
    X: np.ndarray,
    y: np.ndarray,
    size: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified subsample of data for computationally expensive baselines."""
    if len(X) <= size:
        return X, y
    _X_train, X_sel, _y_train, y_sel = train_test_split(
        X,
        y,
        test_size=size,
        random_state=seed,
        stratify=y if len(np.unique(y)) > 1 else None,
    )
    return X_sel, y_sel


# -----------------------------------------------------------------------------
# Near-OOD Distribution Shift Constructors
# -----------------------------------------------------------------------------
# These functions create Near-OOD test sets that simulate realistic deployment
# scenarios: broken feature correlations, sensor noise, and missing data.

def _apply_feature_permutation(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Create Near-OOD by independently permuting each feature column.

    This breaks inter-feature correlations while preserving marginal distributions.
    Simulates scenarios where feature relationships change (e.g., concept drift).
    """
    X_perm = np.copy(X)
    for i in range(X_perm.shape[1]):
        rng.shuffle(X_perm[:, i])
    return X_perm


def _apply_noise_shift(
    X: np.ndarray,
    X_ref: np.ndarray,
    noise_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Create Near-OOD by adding Gaussian noise scaled by feature standard deviation.

    Simulates measurement noise or sensor degradation. noise_scale=0.5 means
    additive noise with std = 0.5 * feature_std.
    """
    sigma = np.nanstd(X_ref, axis=0)
    sigma = np.where(np.isfinite(sigma), sigma, 0.0)
    sigma = np.clip(sigma, 1e-6, None)  # Avoid division by zero
    return X + rng.normal(0.0, noise_scale * sigma, size=X.shape)


def _apply_missingness(
    X: np.ndarray,
    missing_rate: float,
    rng: np.random.Generator,
    imputer: SimpleImputer,
) -> np.ndarray:
    """
    Create Near-OOD by introducing random missingness and imputing.

    Simulates sensor failures or incomplete data collection. The imputer
    (fit on training data) fills missing values, creating subtle distribution shift.
    """
    X_miss = np.array(X, copy=True)
    mask = rng.random(X_miss.shape) < missing_rate
    X_miss[mask] = np.nan
    return imputer.transform(X_miss)

@dataclass(frozen=True)
class OperatingPointConfig:
    """
    Configuration for practical operating-point analysis.

    - calib_frac: fraction of each split used to learn a threshold (rest used for evaluation).
    - id_fpr_targets: target false-alarm rates on ID calibration data.
    - priors: assumed OOD prevalence values for expected-rate calculations.
    - youden_cross: if True, learn a threshold on ID vs OOD_train (Youden's J) and evaluate on ID vs OOD_test.
    """

    calib_frac: float = 0.5
    id_fpr_targets: Tuple[float, ...] = (0.001, 0.01, 0.05)
    priors: Tuple[float, ...] = (0.001, 0.01, 0.05, 0.1)
    youden_cross: bool = True

def _split_idx(n: int, frac: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Split indices into calibration and evaluation sets for operating point analysis."""
    if n <= 1:
        return np.arange(n), np.array([], dtype=int)
    frac = float(np.clip(frac, 0.05, 0.95))
    perm = rng.permutation(n)
    k = int(round(n * frac))
    k = int(np.clip(k, 1, n - 1))
    return perm[:k], perm[k:]


def _threshold_at_fpr(id_scores: np.ndarray, target_fpr: float) -> float:
    """
    Find threshold that achieves target false-positive rate on ID data.

    This simulates a deployment scenario where we set the threshold on ID
    calibration data to control the false alarm rate.
    """
    id_scores = id_scores[np.isfinite(id_scores)]
    if id_scores.size == 0:
        return np.nan
    q = float(np.clip(1.0 - target_fpr, 0.0, 1.0))
    return float(np.quantile(id_scores, q))


def _youden_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Find threshold maximizing Youden's J statistic (TPR - FPR).

    Used for cross-OOD transfer experiments: learn threshold on one OOD type,
    evaluate on another. This tests how well thresholds generalize.
    """
    try:
        fpr, tpr, thr = roc_curve(y_true, y_score)
    except Exception:
        return np.nan
    if thr.size == 0:
        return np.nan
    if thr.size == 1:
        return float(thr[0])
    # Skip the first threshold (typically inf) to avoid degenerate "never alarm"
    j = tpr[1:] - fpr[1:]
    idx = 1 + int(np.nanargmax(j))
    t = float(thr[idx])
    if np.isfinite(t):
        return t
    finite = np.isfinite(thr)
    if not finite.any():
        return np.nan
    j2 = tpr[finite] - fpr[finite]
    return float(thr[finite][int(np.nanargmax(j2))])


def _binary_rates(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> Tuple[float, float]:
    """
    Compute FPR and TPR at a fixed threshold.

    Returns (false_positive_rate, true_positive_rate) for binary OOD detection.
    """
    if not np.isfinite(threshold):
        return np.nan, np.nan
    y_true = y_true.astype(int)
    y_pred = (y_score >= threshold).astype(int)  # 1 => OOD alarm
    id_mask = y_true == 0
    ood_mask = y_true == 1
    fpr = float(np.mean(y_pred[id_mask] == 1)) if id_mask.any() else np.nan
    tpr = float(np.mean(y_pred[ood_mask] == 1)) if ood_mask.any() else np.nan
    return fpr, tpr

def compute_operating_points(task_results: pd.DataFrame, op_cfg: OperatingPointConfig) -> pd.DataFrame:
    """
    Compute thresholded operating-point metrics per run/benchmark/model.

    This produces two kinds of experiments:
    1) `scheme=id_fpr`: learn threshold on ID calibration subset to hit target ID false-alarm,
       evaluate on held-out ID vs (Far or Near) OOD.
    2) `scheme=youden_cross` (optional): learn threshold on (ID vs OOD_train) calibration to maximize
       Youden's J, evaluate on held-out ID vs OOD_test (Far↔Near transfer).
    """
    group_cols = ["run_id", "run_seed", "benchmark", "model", "mnist_near_ood"]
    rows: List[Dict[str, Any]] = []

    for keys, group in task_results.groupby(group_cols, dropna=False):
        run_seed = int(keys[1])
        rng = np.random.default_rng(run_seed)

        id_df = group[group["data_type"] == "ID"]
        far_df = group[group["data_type"] == "Far_OOD"]
        near_df = group[group["data_type"] == "Near_OOD"]
        if id_df.empty:
            continue

        id_cal_idx, id_ev_idx = _split_idx(len(id_df), op_cfg.calib_frac, rng)
        far_cal_idx, far_ev_idx = _split_idx(len(far_df), op_cfg.calib_frac, rng) if not far_df.empty else (None, None)
        near_cal_idx, near_ev_idx = _split_idx(len(near_df), op_cfg.calib_frac, rng) if not near_df.empty else (None, None)

        for method_name, score_col, invert, _latency_col in OOD_METHOD_SPECS:
            if (method_name == "RF_EnsVar" and keys[3] != "RF") or (score_col not in group.columns):
                continue

            def _score(df: pd.DataFrame) -> np.ndarray:
                s = df[score_col].to_numpy(dtype=float)
                return -s if invert else s

            id_scores = _score(id_df)
            id_cal_scores = id_scores[id_cal_idx]
            id_ev_scores = id_scores[id_ev_idx]
            id_cal_scores = id_cal_scores[np.isfinite(id_cal_scores)]
            id_ev_scores = id_ev_scores[np.isfinite(id_ev_scores)]
            if len(id_cal_scores) < 2 or len(id_ev_scores) < 2:
                continue

            # --- Scheme 1: ID-only thresholding at target false-alarm rates ---
            for target_fpr in op_cfg.id_fpr_targets:
                thr = _threshold_at_fpr(id_cal_scores, float(target_fpr))
                fpr_cal, _ = _binary_rates(np.zeros_like(id_cal_scores, dtype=int), id_cal_scores, thr)
                fpr_ev, _ = _binary_rates(np.zeros_like(id_ev_scores, dtype=int), id_ev_scores, thr)

                for ood_type, ood_df, cal_idx, ev_idx in (
                    ("Far_OOD", far_df, far_cal_idx, far_ev_idx),
                    ("Near_OOD", near_df, near_cal_idx, near_ev_idx),
                ):
                    if ood_df is None or ood_df.empty or cal_idx is None or ev_idx is None:
                        continue
                    ood_scores = _score(ood_df)
                    ood_cal_scores = ood_scores[cal_idx]
                    ood_ev_scores = ood_scores[ev_idx]
                    ood_cal_scores = ood_cal_scores[np.isfinite(ood_cal_scores)]
                    ood_ev_scores = ood_ev_scores[np.isfinite(ood_ev_scores)]
                    if len(ood_cal_scores) < 2 or len(ood_ev_scores) < 2:
                        continue
                    _, tpr_cal = _binary_rates(np.ones_like(ood_cal_scores, dtype=int), ood_cal_scores, thr)

                    y_eval = np.concatenate([np.zeros_like(id_ev_scores, dtype=int), np.ones_like(ood_ev_scores, dtype=int)])
                    s_eval = np.concatenate([id_ev_scores, ood_ev_scores])
                    fpr_eval, tpr_eval = _binary_rates(y_eval, s_eval, thr)

                    rows.append(
                        {
                            "run_id": keys[0],
                            "run_seed": keys[1],
                            "benchmark": keys[2],
                            "model": keys[3],
                            "mnist_near_ood": keys[4],
                            "method": method_name,
                            "scheme": "id_fpr",
                            "train_ood_type": "none",
                            "test_ood_type": ood_type,
                            "target_fpr": float(target_fpr),
                            "threshold": float(thr),
                            "id_fpr_cal": float(fpr_cal),
                            "id_fpr_eval": float(fpr_eval),
                            "ood_tpr_cal": float(tpr_cal),
                            "ood_tpr_eval": float(tpr_eval),
                            "n_id_cal": int(len(id_cal_scores)),
                            "n_id_eval": int(len(id_ev_scores)),
                            "n_ood_cal": int(len(ood_cal_scores)),
                            "n_ood_eval": int(len(ood_ev_scores)),
                        }
                    )

            # --- Scheme 2: OOD-aware thresholding evaluated under a different OOD type ---
            if op_cfg.youden_cross and (not far_df.empty) and (not near_df.empty):
                for train_ood_type, test_ood_type, train_df, test_df, train_cal_idx, test_ev_idx in (
                    ("Far_OOD", "Near_OOD", far_df, near_df, far_cal_idx, near_ev_idx),
                    ("Near_OOD", "Far_OOD", near_df, far_df, near_cal_idx, far_ev_idx),
                ):
                    if train_cal_idx is None or test_ev_idx is None:
                        continue
                    train_scores = _score(train_df)[train_cal_idx]
                    test_scores = _score(test_df)[test_ev_idx]
                    train_scores = train_scores[np.isfinite(train_scores)]
                    test_scores = test_scores[np.isfinite(test_scores)]
                    if len(train_scores) < 2 or len(test_scores) < 2:
                        continue

                    y_cal = np.concatenate([np.zeros_like(id_cal_scores, dtype=int), np.ones_like(train_scores, dtype=int)])
                    s_cal = np.concatenate([id_cal_scores, train_scores])
                    if len(np.unique(y_cal)) < 2:
                        continue
                    thr = _youden_threshold(y_cal, s_cal)
                    fpr_cal, tpr_cal = _binary_rates(y_cal, s_cal, thr)

                    y_eval = np.concatenate([np.zeros_like(id_ev_scores, dtype=int), np.ones_like(test_scores, dtype=int)])
                    s_eval = np.concatenate([id_ev_scores, test_scores])
                    fpr_eval, tpr_eval = _binary_rates(y_eval, s_eval, thr)

                    rows.append(
                        {
                            "run_id": keys[0],
                            "run_seed": keys[1],
                            "benchmark": keys[2],
                            "model": keys[3],
                            "mnist_near_ood": keys[4],
                            "method": method_name,
                            "scheme": "youden_cross",
                            "train_ood_type": train_ood_type,
                            "test_ood_type": test_ood_type,
                            "target_fpr": np.nan,
                            "threshold": float(thr),
                            "id_fpr_cal": float(fpr_cal),
                            "id_fpr_eval": float(fpr_eval),
                            "ood_tpr_cal": float(tpr_cal),
                            "ood_tpr_eval": float(tpr_eval),
                            "n_id_cal": int(len(id_cal_scores)),
                            "n_id_eval": int(len(id_ev_scores)),
                            "n_ood_cal": int(len(train_scores)),
                            "n_ood_eval": int(len(test_scores)),
                        }
                    )

    return pd.DataFrame(rows)


def _stratified_train_eval_idx(
    y: np.ndarray,
    train_frac: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a stratified train/eval split for held-out fusion experiments."""
    y = np.asarray(y, dtype=int)
    idx = np.arange(len(y))
    if len(idx) <= 3:
        return idx, np.array([], dtype=int)
    train_frac = float(np.clip(train_frac, 0.1, 0.9))
    train_idx, eval_idx = train_test_split(
        idx,
        train_size=train_frac,
        stratify=y if len(np.unique(y)) > 1 else None,
        random_state=seed,
    )
    return np.asarray(train_idx, dtype=int), np.asarray(eval_idx, dtype=int)


def compute_fusion_ablation_metrics(task_results: pd.DataFrame, fusion_cfg: FusionAblationConfig) -> pd.DataFrame:
    """
    Evaluate held-out fusion and dynamic-feature ablation models on each run.

    The analysis uses a stratified train/eval split of ID vs OOD pairs within a
    single setting, then fits lightweight logistic regression models to test
    whether dynamic trajectory features add complementary value to strong
    baselines.
    """
    group_cols = ["run_id", "run_seed", "benchmark", "model", "mnist_near_ood"]
    dynamic_cols = ["lazy_depth_norm", "lazy_volatility", "lazy_flips", "lazy_rho_stop"]
    direct_specs = [
        ("MSP", "baseline_msp", True),
        ("MaxProb(Lazy)", "lazy_max_prob", True),
        ("Mahalanobis", "baseline_maha", False),
        ("KNN_Dist", "baseline_knn_dist", False),
    ]
    fusion_specs = [
        ("DynamicOnly", dynamic_cols),
        ("Dynamic+MaxProb", dynamic_cols + ["lazy_max_prob"]),
        ("Dynamic+MSP", dynamic_cols + ["baseline_msp"]),
        ("Dynamic+Mahalanobis", dynamic_cols + ["baseline_maha"]),
        ("Dynamic+KNN_Dist", dynamic_cols + ["baseline_knn_dist"]),
    ]
    rows: List[Dict[str, Any]] = []

    for keys, group in task_results.groupby(group_cols, dropna=False):
        run_seed = int(keys[1])

        for offset, ood_type in enumerate(("Far_OOD", "Near_OOD")):
            pair = group[group["data_type"].isin(("ID", ood_type))].reset_index(drop=True)
            if pair.empty or len(np.unique(pair["is_ood"])) < 2:
                continue

            y = pair["is_ood"].to_numpy(dtype=int)
            train_idx, eval_idx = _stratified_train_eval_idx(y, fusion_cfg.train_frac, run_seed + 1009 * (offset + 1))
            if eval_idx.size == 0:
                continue

            train_df = pair.iloc[train_idx].reset_index(drop=True)
            eval_df = pair.iloc[eval_idx].reset_index(drop=True)
            y_train = train_df["is_ood"].to_numpy(dtype=int)
            y_eval = eval_df["is_ood"].to_numpy(dtype=int)
            if len(np.unique(y_train)) < 2 or len(np.unique(y_eval)) < 2:
                continue

            for method_name, score_col, invert in direct_specs:
                if score_col not in eval_df.columns:
                    continue
                score = eval_df[score_col].to_numpy(dtype=float)
                if invert:
                    score = -score
                valid = np.isfinite(score)
                if valid.sum() < 2 or len(np.unique(y_eval[valid])) < 2:
                    continue
                auroc = safe_auroc(y_eval[valid], score[valid])
                fpr95 = fpr_at_tpr(y_eval[valid], score[valid]) if np.isfinite(auroc) else np.nan
                rows.append(
                    {
                        "run_id": keys[0],
                        "run_seed": keys[1],
                        "benchmark": keys[2],
                        "model": keys[3],
                        "mnist_near_ood": keys[4],
                        "ood_type": ood_type,
                        "method": method_name,
                        "analysis_type": "direct",
                        "auroc": auroc,
                        "fpr95": fpr95,
                        "latency_ms_per_instance": np.nan,
                        "n_samples": int(valid.sum()),
                        "n_train": int(len(y_train)),
                        "n_eval": int(valid.sum()),
                    }
                )

            for method_name, feature_cols in fusion_specs:
                if any(c not in pair.columns for c in feature_cols):
                    continue

                X_train = train_df[feature_cols].to_numpy(dtype=float)
                X_eval = eval_df[feature_cols].to_numpy(dtype=float)
                tr_ok = np.isfinite(X_train).all(axis=1)
                ev_ok = np.isfinite(X_eval).all(axis=1)
                X_train = X_train[tr_ok]
                X_eval = X_eval[ev_ok]
                y_train_valid = y_train[tr_ok]
                y_eval_valid = y_eval[ev_ok]

                if len(X_train) < 4 or len(X_eval) < 2:
                    continue
                if len(np.unique(y_train_valid)) < 2 or len(np.unique(y_eval_valid)) < 2:
                    continue

                try:
                    scaler = StandardScaler().fit(X_train)
                    X_train_scaled = scaler.transform(X_train)
                    X_eval_scaled = scaler.transform(X_eval)
                    clf = LogisticRegression(max_iter=fusion_cfg.max_iter, solver="lbfgs")
                    clf.fit(X_train_scaled, y_train_valid)
                    score = clf.predict_proba(X_eval_scaled)[:, 1]
                except Exception as exc:
                    warnings.warn(f"Fusion method '{method_name}' skipped: {exc}")
                    continue

                auroc = safe_auroc(y_eval_valid, score)
                fpr95 = fpr_at_tpr(y_eval_valid, score) if np.isfinite(auroc) else np.nan
                rows.append(
                    {
                        "run_id": keys[0],
                        "run_seed": keys[1],
                        "benchmark": keys[2],
                        "model": keys[3],
                        "mnist_near_ood": keys[4],
                        "ood_type": ood_type,
                        "method": method_name,
                        "analysis_type": "logreg",
                        "auroc": auroc,
                        "fpr95": fpr95,
                        "latency_ms_per_instance": np.nan,
                        "n_samples": int(len(y_eval_valid)),
                        "n_train": int(len(y_train_valid)),
                        "n_eval": int(len(y_eval_valid)),
                    }
                )

    return pd.DataFrame(rows)

def expand_operating_points_with_priors(op_df: pd.DataFrame, priors: Tuple[float, ...]) -> pd.DataFrame:
    if op_df.empty:
        return op_df
    out = []
    for prior in priors:
        pi = float(prior)
        tmp = op_df.copy()
        tmp["ood_prior"] = pi
        tmp["alarm_rate"] = pi * tmp["ood_tpr_eval"] + (1.0 - pi) * tmp["id_fpr_eval"]
        tmp["false_alarm_rate_stream"] = (1.0 - pi) * tmp["id_fpr_eval"]
        tmp["missed_ood_rate_stream"] = pi * (1.0 - tmp["ood_tpr_eval"])
        denom = tmp["alarm_rate"].to_numpy(dtype=float)
        num = (pi * tmp["ood_tpr_eval"]).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            tmp["precision_alarm"] = np.where(denom > 0, num / denom, np.nan)
        out.append(tmp)
    return pd.concat(out, ignore_index=True)

def summarize_operating_points(op_df: pd.DataFrame, group_cols: List[str], metric_cols: List[str]) -> pd.DataFrame:
    if op_df.empty:
        return op_df
    agg = {c: ["mean", "std", "count"] for c in metric_cols}
    summary = op_df.groupby(group_cols, dropna=False).agg(agg)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    for c in metric_cols:
        summary = _add_ci95(summary, f"{c}_mean", f"{c}_std", f"{c}_count", f"{c}_ci95")
    return summary


def summarize_and_save_reports(
    metrics_parts: List[pd.DataFrame],
    outdir: Path,
    timestamp: str,
    prefix: str = "ood_metrics",
) -> Tuple[Path, Path]:
    """Aggregates per-run metrics, prints summaries, and saves CSV reports."""
    if not metrics_parts:
        raise ValueError("No metrics to summarize.")

    metrics_df = pd.concat(metrics_parts, ignore_index=True)
    if metrics_df.empty:
        raise ValueError("Metrics could not be computed.")

    metrics_summary_path = outdir / f"phase2_{prefix}_summary_{timestamp}.csv"
    metrics_df.to_csv(metrics_summary_path, index=False)

    group_cols = ["benchmark", "model", "mnist_near_ood", "ood_type", "method"]
    summary = metrics_df.groupby(group_cols, dropna=False).agg(
        auroc_mean=("auroc", "mean"),
        auroc_std=("auroc", "std"),
        auroc_n=("auroc", "count"),
        fpr95_mean=("fpr95", "mean"),
        fpr95_std=("fpr95", "std"),
        fpr95_n=("fpr95", "count"),
        latency_mean=("latency_ms_per_instance", "mean"),
        latency_std=("latency_ms_per_instance", "std"),
        latency_n=("latency_ms_per_instance", "count"),
    ).reset_index()

    summary = _add_ci95(summary, "auroc_mean", "auroc_std", "auroc_n", "auroc_ci95")
    summary = _add_ci95(summary, "fpr95_mean", "fpr95_std", "fpr95_n", "fpr95_ci95")
    summary = _add_ci95(summary, "latency_mean", "latency_std", "latency_n", "latency_ci95")

    across_path = outdir / f"phase2_{prefix}_across_runs_{timestamp}.csv"
    summary.to_csv(across_path, index=False)

    print(f"Saved metrics summary to '{metrics_summary_path}'")
    print(f"Saved across-run summary to '{across_path}'")
    return metrics_summary_path, across_path


def summarize_fusion_gain_reports(
    fusion_parts: List[pd.DataFrame],
    outdir: Path,
    timestamp: str,
) -> Tuple[Path, Path]:
    """
    Summarize held-out fusion gains against their matched baselines.

    Produces a per-run delta table plus an across-run summary with win counts.
    """
    if not fusion_parts:
        raise ValueError("No fusion metrics to summarize.")

    fusion_df = pd.concat(fusion_parts, ignore_index=True)
    if fusion_df.empty:
        raise ValueError("Fusion metrics could not be computed.")

    comparisons = {
        "DynamicOnly": ["MSP", "MaxProb(Lazy)"],
        "Dynamic+MaxProb": ["MaxProb(Lazy)"],
        "Dynamic+MSP": ["MSP"],
        "Dynamic+Mahalanobis": ["Mahalanobis"],
        "Dynamic+KNN_Dist": ["KNN_Dist"],
    }
    key_cols = ["run_id", "run_seed", "benchmark", "model", "mnist_near_ood", "ood_type"]
    pair_rows: List[Dict[str, Any]] = []

    for keys, group in fusion_df.groupby(key_cols, dropna=False):
        by_method = {method: row for method, row in group.set_index("method").iterrows()}
        for fusion_method, baseline_methods in comparisons.items():
            fusion_row = by_method.get(fusion_method)
            if fusion_row is None:
                continue
            for baseline_method in baseline_methods:
                baseline_row = by_method.get(baseline_method)
                if baseline_row is None:
                    continue
                pair_rows.append(
                    {
                        "run_id": keys[0],
                        "run_seed": keys[1],
                        "benchmark": keys[2],
                        "model": keys[3],
                        "mnist_near_ood": keys[4],
                        "ood_type": keys[5],
                        "fusion_method": fusion_method,
                        "baseline_method": baseline_method,
                        "fusion_auroc": fusion_row["auroc"],
                        "baseline_auroc": baseline_row["auroc"],
                        "delta_auroc": fusion_row["auroc"] - baseline_row["auroc"],
                        "fusion_fpr95": fusion_row["fpr95"],
                        "baseline_fpr95": baseline_row["fpr95"],
                        "delta_fpr95": fusion_row["fpr95"] - baseline_row["fpr95"],
                        "win_auroc": bool(fusion_row["auroc"] > baseline_row["auroc"]),
                        "win_fpr95": bool(fusion_row["fpr95"] < baseline_row["fpr95"]),
                        "win_both": bool(
                            (fusion_row["auroc"] > baseline_row["auroc"])
                            and (fusion_row["fpr95"] < baseline_row["fpr95"])
                        ),
                    }
                )

    pair_df = pd.DataFrame(pair_rows)
    if pair_df.empty:
        raise ValueError("No matched fusion/baseline comparisons could be formed.")

    raw_path = outdir / f"phase2_fusion_gain_pairs_{timestamp}.csv"
    pair_df.to_csv(raw_path, index=False)

    group_cols = ["benchmark", "model", "mnist_near_ood", "ood_type", "fusion_method", "baseline_method"]
    summary = pair_df.groupby(group_cols, dropna=False).agg(
        delta_auroc_mean=("delta_auroc", "mean"),
        delta_auroc_std=("delta_auroc", "std"),
        delta_auroc_n=("delta_auroc", "count"),
        delta_fpr95_mean=("delta_fpr95", "mean"),
        delta_fpr95_std=("delta_fpr95", "std"),
        delta_fpr95_n=("delta_fpr95", "count"),
        win_auroc_count=("win_auroc", "sum"),
        win_fpr95_count=("win_fpr95", "sum"),
        win_both_count=("win_both", "sum"),
    ).reset_index()
    summary = _add_ci95(summary, "delta_auroc_mean", "delta_auroc_std", "delta_auroc_n", "delta_auroc_ci95")
    summary = _add_ci95(summary, "delta_fpr95_mean", "delta_fpr95_std", "delta_fpr95_n", "delta_fpr95_ci95")

    summary_path = outdir / f"phase2_fusion_gain_summary_{timestamp}.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved fusion gain pairs to '{raw_path}'")
    print(f"Saved fusion gain summary to '{summary_path}'")
    return raw_path, summary_path

# =============================================================================
# SECTION 1: Data Loading - Benchmark Datasets
# =============================================================================
# Each benchmark provides ID train/test splits plus Far-OOD and Near-OOD test sets.
# - MNIST: Image classification, Far-OOD=Fashion-MNIST, Near-OOD=EMNIST/Rotated
# - Covertype: Tabular forest cover prediction, Far-OOD=semantic shift (classes 4-7)
# - HIGGS: Tabular physics classification, Far-OOD=permuted features
# - Adult / Credit Default / Breast Cancer: Real-world tabular datasets with
#   train-fitted preprocessing, Far-OOD=held-out high-shift subgroup, and configurable Near-OOD


def get_mnist_benchmark(near_ood: str = "emnist", seed: int = 42) -> Tuple[np.ndarray, ...]:
    """
    Load MNIST benchmark with configurable Near-OOD dataset.

    Args:
        near_ood: 'emnist' (handwritten letters) or 'rotated' (90° rotation)
        seed: Random seed for reproducible train/test splits

    Returns:
        Tuple of (X_train, y_train, X_test, y_test, X_ood_far, y_ood_far, X_ood_near, y_ood_near)
        - Far-OOD: Fashion-MNIST (different domain entirely)
        - Near-OOD: EMNIST letters or rotated digits (subtle shift)
    """
    print("   [Data] Loading MNIST vs Fashion-MNIST vs Near-OOD...")
    def align_features(X_in, n_features, label):
        if X_in.shape[1] == n_features: return X_in
        if X_in.shape[1] > n_features:
            return X_in[:, :n_features]
        pad = n_features - X_in.shape[1]
        return np.pad(X_in, ((0, 0), (0, pad)), mode="constant")

    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    X, y = mnist.data / 255.0, mnist.target.astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=20000, test_size=5000, stratify=y, random_state=seed)

    fmnist = fetch_openml('Fashion-MNIST', version=1, as_frame=False, parser='auto')
    X_ood_far, y_ood_far = fmnist.data / 255.0, fmnist.target.astype(int)
    _, X_ood_far, _, y_ood_far = train_test_split(X_ood_far, y_ood_far, test_size=5000, random_state=seed)

    X_ood_near = None
    try:
        X_emnist, y_emnist = _load_emnist_letters_with_fallback()
        _, X_ood_near, _, y_ood_near = train_test_split(X_emnist, y_emnist, test_size=5000, stratify=y_emnist, random_state=seed)
    except Exception:
        near_ood = "rotated"
    
    if near_ood == "rotated":
        X_test_reshaped = X_test.reshape(-1, 28, 28)
        X_ood_near = np.array([rotate(img, 90, reshape=False) for img in X_test_reshaped]).reshape(-1, 784)
        y_ood_near = y_test.copy()

    X_ood_far = align_features(X_ood_far, X_train.shape[1], "Fashion-MNIST")
    X_ood_near = align_features(X_ood_near, X_train.shape[1], "EMNIST/Rotated")
    return X_train, y_train, X_test, y_test, X_ood_far, y_ood_far, X_ood_near, y_ood_near


def _make_dense_onehot_encoder() -> OneHotEncoder:
    """Create a dense one-hot encoder across sklearn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _fetch_openml_with_fallback(
    candidates: Sequence[Dict[str, Any]],
    dataset_label: str,
    *,
    as_frame: bool,
    parser: str = "auto",
):
    """
    Fetch an OpenML dataset using multiple identifiers.

    This avoids brittle dependence on a single numeric dataset id when the same
    dataset may also be reachable by name/version or by an older mirrored id.
    """
    errors: List[str] = []
    for spec in candidates:
        fetch_kwargs = dict(spec)
        fetch_kwargs["as_frame"] = as_frame
        fetch_kwargs["parser"] = parser
        try:
            return fetch_openml(**fetch_kwargs)
        except Exception as exc:
            errors.append(f"{spec}: {exc}")
    joined = "; ".join(errors)
    raise RuntimeError(f"Unable to fetch OpenML dataset '{dataset_label}'. Tried: {joined}")


def _load_emnist_letters_with_fallback() -> Tuple[np.ndarray, np.ndarray]:
    """
    Load EMNIST Letters with a torchvision fallback when the OpenML alias fails.

    Returns:
        Tuple (X, y) with flattened float32 pixels scaled to [0, 1].
    """
    errors: List[str] = []
    try:
        emnist = fetch_openml("EMNIST_Letters", as_frame=False, parser="auto")
        return emnist.data.astype(np.float32) / 255.0, emnist.target.astype(int)
    except Exception as exc:
        errors.append(f"OpenML: {exc}")

    try:
        from torchvision.datasets import EMNIST
    except Exception as exc:
        errors.append(f"torchvision import: {exc}")
        raise RuntimeError("EMNIST Letters could not be loaded. " + "; ".join(errors))

    try:
        root = Path.home() / ".cache" / "torchvision"
        splits = [
            EMNIST(root=str(root), split="letters", train=True, download=True),
            EMNIST(root=str(root), split="letters", train=False, download=True),
        ]
        X_parts: List[np.ndarray] = []
        y_parts: List[np.ndarray] = []
        for split in splits:
            X_parts.append(split.data.numpy().reshape(len(split.data), -1).astype(np.float32) / 255.0)
            y_parts.append(split.targets.numpy().astype(int))
        return np.concatenate(X_parts, axis=0), np.concatenate(y_parts, axis=0)
    except Exception as exc:
        errors.append(f"torchvision EMNIST: {exc}")
        raise RuntimeError("EMNIST Letters could not be loaded. " + "; ".join(errors))


def _ensure_tabular_frame(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Convert tabular input to a DataFrame while preserving existing column names."""
    if isinstance(X, pd.DataFrame):
        return X.copy().reset_index(drop=True)
    return pd.DataFrame(X).reset_index(drop=True)


def _encode_target_labels(y: Any) -> np.ndarray:
    """Map target labels to consecutive integers for sklearn classifiers."""
    y_series = pd.Series(y).reset_index(drop=True)
    if pd.api.types.is_bool_dtype(y_series):
        return y_series.astype(int).to_numpy(dtype=int)
    if pd.api.types.is_numeric_dtype(y_series):
        y_num = pd.to_numeric(y_series, errors="coerce")
        if y_num.notna().all():
            unique_vals = sorted(pd.unique(y_num))
            if set(unique_vals).issubset({0, 1}):
                return y_num.astype(int).to_numpy(dtype=int)
    y_str = y_series.astype(str).str.strip()
    labels = sorted(y_str.unique())
    mapping = {label: idx for idx, label in enumerate(labels)}
    return y_str.map(mapping).to_numpy(dtype=int)


def _fit_tabular_preprocessor(
    X_train_raw: pd.DataFrame | np.ndarray,
) -> Tuple[ColumnTransformer, StandardScaler, np.ndarray]:
    """Fit train-only preprocessing for numeric and categorical tabular features."""
    X_train_df = _ensure_tabular_frame(X_train_raw)
    numeric_cols = X_train_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_train_df.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", _make_dense_onehot_encoder()),
                    ]
                ),
                categorical_cols,
            )
        )
    if not transformers:
        raise ValueError("No usable features found for tabular preprocessing.")

    preprocessor = ColumnTransformer(transformers, sparse_threshold=0.0)
    X_train_proc = preprocessor.fit_transform(X_train_df)
    scaler = StandardScaler().fit(X_train_proc)
    return preprocessor, scaler, scaler.transform(X_train_proc)


def _transform_tabular_with_preprocessor(
    preprocessor: ColumnTransformer,
    scaler: StandardScaler,
    X_raw: pd.DataFrame | np.ndarray,
) -> np.ndarray:
    """Apply fitted tabular preprocessing to a new split."""
    X_df = _ensure_tabular_frame(X_raw)
    return scaler.transform(preprocessor.transform(X_df))


def _resolve_subgroup_series(
    X_df: pd.DataFrame,
    subgroup_feature: str | int | Sequence[str | int] | None,
) -> pd.Series:
    """Return a numeric subgroup-defining feature with robust fallback behavior."""
    if subgroup_feature is None:
        candidates: List[str | int] = []
    elif isinstance(subgroup_feature, (list, tuple)):
        candidates = list(subgroup_feature)
    else:
        candidates = [subgroup_feature]

    subgroup_key: str | int | None = None
    lowered = {str(col).lower(): col for col in X_df.columns}
    for candidate in candidates:
        if candidate in X_df.columns:
            subgroup_key = candidate
            break
        if isinstance(candidate, str):
            resolved = lowered.get(candidate.lower())
            if resolved is not None:
                subgroup_key = resolved
                break
    if subgroup_key is None:
        subgroup_series = pd.to_numeric(X_df.iloc[:, 0], errors="coerce")
    else:
        subgroup_series = pd.to_numeric(X_df[subgroup_key], errors="coerce")
    median = subgroup_series.median()
    fill_value = float(median) if np.isfinite(median) else 0.0
    return subgroup_series.fillna(fill_value)


def _build_generic_tabular_benchmark(
    X_raw: pd.DataFrame | np.ndarray,
    y_raw: Any,
    seed: int,
    near_ood: str,
    near_noise_scale: float,
    near_missing_rate: float,
    dataset_label: str,
    subgroup_feature: str | int | Sequence[str | int] | None,
    train_size: int = 20000,
    test_size: int = 5000,
) -> Tuple[np.ndarray, ...]:
    """
    Build a tabular benchmark with train-only preprocessing and synthetic shifts.

    Far-OOD is a held-out high-shift subgroup defined on a raw feature before
    preprocessing. Near-OOD can be permutation, noise, missingness, or a milder
    held-out subgroup; if the subgroup split is too small, the code falls back
    to the synthetic permutation shift.
    """
    print(f"   [Data] Loading {dataset_label}...")
    rng = np.random.default_rng(seed)
    X_df = _ensure_tabular_frame(X_raw)
    y = _encode_target_labels(y_raw)

    X_ood_near_raw = None
    y_ood_near_raw = None
    subgroup_series = _resolve_subgroup_series(X_df, subgroup_feature)
    subgroup_values = subgroup_series.to_numpy(dtype=float)
    far_cut = float(np.quantile(subgroup_values, 0.85))
    far_mask = subgroup_series > far_cut
    if far_mask.sum() < 20 or (~far_mask).sum() < 20:
        far_mask[:] = False

    id_mask = ~far_mask
    X_ood_far_raw = None
    y_ood_far_raw = None
    if far_mask.any():
        X_ood_far_raw = X_df.loc[far_mask].reset_index(drop=True)
        y_ood_far_raw = y[far_mask.to_numpy()]

    if near_ood == "subgroup":
        near_low = float(np.quantile(subgroup_values, 0.70))
        near_mask = (subgroup_series > near_low) & (~far_mask)
        if near_mask.sum() >= 20 and (~(far_mask | near_mask)).sum() >= 20:
            X_ood_near_raw = X_df.loc[near_mask].reset_index(drop=True)
            y_ood_near_raw = y[near_mask.to_numpy()]
            id_mask = ~(far_mask | near_mask)
        else:
            near_ood = "permute"

    X_id = X_df.loc[id_mask].reset_index(drop=True)
    y_id = y[id_mask.to_numpy()]

    X_train_raw, X_test_raw, y_train, y_test = _safe_train_test_split(
        X_id,
        y_id,
        train_size=train_size,
        test_size=test_size,
        seed=seed,
    )
    preprocessor, scaler, X_train = _fit_tabular_preprocessor(X_train_raw)
    X_test = _transform_tabular_with_preprocessor(preprocessor, scaler, X_test_raw)

    if X_ood_far_raw is not None and len(X_ood_far_raw) > 0:
        X_ood_far = _transform_tabular_with_preprocessor(preprocessor, scaler, X_ood_far_raw)
        y_ood_far = np.asarray(y_ood_far_raw, dtype=int)
        X_ood_far, y_ood_far = _sample_subset(X_ood_far, y_ood_far, size=test_size, seed=seed)
    else:
        X_ood_far = _apply_feature_permutation(X_test, rng)
        y_ood_far = y_test.copy()

    if near_ood == "subgroup" and X_ood_near_raw is not None:
        X_ood_near = _transform_tabular_with_preprocessor(preprocessor, scaler, X_ood_near_raw)
        y_ood_near = np.asarray(y_ood_near_raw, dtype=int)
        X_ood_near, y_ood_near = _sample_subset(X_ood_near, y_ood_near, size=test_size, seed=seed)
    elif near_ood == "noise":
        X_ood_near = _apply_noise_shift(X_test, X_train, near_noise_scale, rng)
        y_ood_near = y_test.copy()
    elif near_ood == "missing":
        imputer = SimpleImputer(strategy="median").fit(X_train)
        X_ood_near = _apply_missingness(X_test, near_missing_rate, rng, imputer)
        y_ood_near = y_test.copy()
    else:
        X_ood_near = _apply_feature_permutation(X_test, rng)
        y_ood_near = y_test.copy()

    return X_train, np.asarray(y_train, dtype=int), X_test, np.asarray(y_test, dtype=int), X_ood_far, np.asarray(y_ood_far, dtype=int), X_ood_near, np.asarray(y_ood_near, dtype=int)

def get_covertype_benchmark(
    seed: int = 42,
    near_ood: str = "permute",
    near_noise_scale: float = 0.5,
    near_missing_rate: float = 0.1,
) -> Tuple[np.ndarray, ...]:
    """
    Load Covertype benchmark with semantic shift as Far-OOD.

    The Covertype dataset predicts forest cover type from cartographic features.
    We use classes 1-3 as ID (common cover types) and classes 4-7 as Far-OOD
    (rare cover types with different feature distributions).

    Args:
        seed: Random seed for reproducible splits
        near_ood: Near-OOD construction method:
            - 'permute': Break feature correlations
            - 'noise': Add Gaussian noise (simulates sensor error)
            - 'missing': Random missingness + imputation
            - 'subgroup': High-elevation samples (covariate shift)
        near_noise_scale: Noise magnitude relative to feature std
        near_missing_rate: Fraction of values to mask as missing

    Returns:
        Standardized data tuple (train, test, far_ood, near_ood)
    """
    print("   [Data] Loading Covertype (Semantic Shift)...")
    cov = fetch_openml('covertype', version=3, as_frame=False, parser='auto')
    X, y = cov.data, cov.target.astype(int)
    
    id_mask = np.isin(y, [1, 2, 3])
    X_id, y_id = X[id_mask], y[id_mask]
    X_ood_raw, y_ood_raw = X[~id_mask], y[~id_mask]

    rng = np.random.default_rng(seed)
    X_ood_near_raw, y_ood_near_raw = None, None
    if near_ood == "subgroup":
        split_val = np.median(X_id[:, 0])
        subgroup_mask = X_id[:, 0] > split_val
        X_ood_near_raw, y_ood_near_raw = X_id[subgroup_mask], y_id[subgroup_mask]
        X_id, y_id = X_id[~subgroup_mask], y_id[~subgroup_mask]

    X_train, X_test, y_train, y_test = _safe_train_test_split(
        X_id, y_id, train_size=20000, test_size=5000, seed=seed
    )

    scaler = StandardScaler().fit(X_train)
    X_train, X_test, X_ood_raw = scaler.transform(X_train), scaler.transform(X_test), scaler.transform(X_ood_raw)

    if len(X_ood_raw) <= 5000:
        X_ood_far, y_ood_far = X_ood_raw, y_ood_raw
    else:
        _, X_ood_far, _, y_ood_far = train_test_split(X_ood_raw, y_ood_raw, test_size=5000, random_state=seed)

    if near_ood == "subgroup" and X_ood_near_raw is not None:
        X_ood_near_raw = scaler.transform(X_ood_near_raw)
        X_ood_near, y_ood_near = _sample_subset(X_ood_near_raw, y_ood_near_raw, size=5000, seed=seed)
    elif near_ood == "noise":
        X_ood_near = _apply_noise_shift(X_test, X_train, near_noise_scale, rng)
        y_ood_near = y_test.copy()
    elif near_ood == "missing":
        imputer = SimpleImputer(strategy="median").fit(X_train)
        X_ood_near = _apply_missingness(X_test, near_missing_rate, rng, imputer)
        y_ood_near = y_test.copy()
    else:
        X_ood_near = _apply_feature_permutation(X_test, rng)
        y_ood_near = y_test.copy()
        
    return X_train, y_train, X_test, y_test, X_ood_far, y_ood_far, X_ood_near, y_ood_near

def get_higgs_benchmark(
    seed: int = 42,
    near_ood: str = "noise",
    near_noise_scale: float = 0.5,
    near_missing_rate: float = 0.1,
) -> Tuple[np.ndarray, ...]:
    """
    Load HIGGS benchmark for physics signal/background classification.

    The HIGGS dataset contains simulated particle physics events with 28 kinematic
    features. Far-OOD uses feature permutation (breaking physics constraints).
    Near-OOD simulates detector calibration issues.

    Args:
        seed: Random seed for reproducible splits
        near_ood: Near-OOD construction ('noise', 'permute', 'missing', 'subgroup')
        near_noise_scale: Noise magnitude for 'noise' method
        near_missing_rate: Missingness rate for 'missing' method

    Returns:
        Imputed data tuple (train, test, far_ood, near_ood)
    """
    print("   [Data] Loading HIGGS (Physics)...")
    rng = np.random.default_rng(seed)
    try:
        higgs = fetch_openml('HIGGS', version=1, as_frame=False, parser='auto')
        X, y = np.asarray(higgs.data, dtype=float), higgs.target.astype(int)
    except Exception:
        print("   [Fallback] Generating Synthetic Physics-like Data...")
        X, y = rng.standard_normal((40000, 28)), rng.integers(0, 2, 40000)

    X = np.where(np.isfinite(X), X, np.nan)
    idx = rng.choice(len(X), 30000, replace=False)
    X_sub, y_sub = X[idx], y[idx]

    X_ood_near_raw, y_ood_near_raw = None, None
    if near_ood == "subgroup":
        split_val = np.nanmedian(X_sub[:, 0])
        subgroup_mask = X_sub[:, 0] > split_val
        X_id, y_id = X_sub[~subgroup_mask], y_sub[~subgroup_mask]
        X_ood_near_raw, y_ood_near_raw = X_sub[subgroup_mask], y_sub[subgroup_mask]
    else:
        X_id, y_id = X_sub, y_sub

    X_train, X_test, y_train, y_test = _safe_train_test_split(
        X_id, y_id, train_size=20000, test_size=5000, seed=seed
    )

    imputer = SimpleImputer(strategy="median").fit(X_train)
    X_train_imp = imputer.transform(X_train)
    X_test_imp = imputer.transform(X_test)

    X_ood_far = _apply_feature_permutation(X_test_imp, rng)
    y_ood_far = y_test.copy()

    if near_ood == "subgroup" and X_ood_near_raw is not None:
        X_ood_near_raw = imputer.transform(X_ood_near_raw)
        X_ood_near, y_ood_near = _sample_subset(X_ood_near_raw, y_ood_near_raw, size=5000, seed=seed)
    elif near_ood == "missing":
        X_ood_near = _apply_missingness(X_test, near_missing_rate, rng, imputer)
        y_ood_near = y_test.copy()
    elif near_ood == "permute":
        X_ood_near = _apply_feature_permutation(X_test_imp, rng)
        y_ood_near = y_test.copy()
    else:
        X_ood_near = _apply_noise_shift(X_test_imp, X_train_imp, near_noise_scale, rng)
        y_ood_near = y_test.copy()

    return X_train_imp, y_train, X_test_imp, y_test, X_ood_far, y_ood_far, X_ood_near, y_ood_near


def get_adult_benchmark(
    seed: int = 42,
    near_ood: str = "missing",
    near_noise_scale: float = 0.5,
    near_missing_rate: float = 0.1,
) -> Tuple[np.ndarray, ...]:
    """
    Load the Adult Income benchmark with mixed-type preprocessing.

    Adult combines numeric and categorical census attributes. We fit one-hot
    encoding and imputation on the ID train split only. Far-OOD is a held-out
    high-age subgroup, while Near-OOD follows the same corruption/population
    shift options used for the other tabular datasets.
    """
    adult = _fetch_openml_with_fallback(
        [
            {"data_id": 1590},
            {"name": "adult", "version": 2},
            {"name": "adult", "version": 1},
        ],
        "Adult Income",
        as_frame=True,
    )
    return _build_generic_tabular_benchmark(
        adult.data,
        adult.target,
        seed=seed,
        near_ood=near_ood,
        near_noise_scale=near_noise_scale,
        near_missing_rate=near_missing_rate,
        dataset_label="Adult Income",
        subgroup_feature=["age", "Age", "AGE"],
    )


def get_credit_default_benchmark(
    seed: int = 42,
    near_ood: str = "missing",
    near_noise_scale: float = 0.5,
    near_missing_rate: float = 0.1,
) -> Tuple[np.ndarray, ...]:
    """
    Load the Default of Credit Card Clients benchmark.

    This benchmark is a real-world credit-risk dataset with mostly numeric
    features. Far-OOD is a held-out high-credit-limit subgroup, while Near-OOD
    uses the standard corruption or subgroup shift options.
    """
    credit = _fetch_openml_with_fallback(
        [
            {"data_id": 45020},
            {"data_id": 42477},
            {"name": "default-of-credit-card-clients", "version": 1},
        ],
        "Default of Credit Card Clients",
        as_frame=True,
    )
    return _build_generic_tabular_benchmark(
        credit.data,
        credit.target,
        seed=seed,
        near_ood=near_ood,
        near_noise_scale=near_noise_scale,
        near_missing_rate=near_missing_rate,
        dataset_label="Default of Credit Card Clients",
        subgroup_feature=["LIMIT_BAL", "limit_bal", "X1", "x1"],
        train_size=15000,
        test_size=5000,
    )


def get_breast_cancer_benchmark(
    seed: int = 42,
    near_ood: str = "missing",
    near_noise_scale: float = 0.5,
    near_missing_rate: float = 0.1,
) -> Tuple[np.ndarray, ...]:
    """
    Load the Wisconsin Breast Cancer benchmark from sklearn.

    This adds a compact medical tabular dataset without relying on network
    access for the benchmark source itself. Far-OOD is a held-out high-radius
    subgroup, while Near-OOD uses the standard corruption or subgroup shifts.
    """
    dataset = load_breast_cancer(as_frame=True)
    return _build_generic_tabular_benchmark(
        dataset.data,
        dataset.target,
        seed=seed,
        near_ood=near_ood,
        near_noise_scale=near_noise_scale,
        near_missing_rate=near_missing_rate,
        dataset_label="Breast Cancer Wisconsin",
        subgroup_feature="mean radius",
        train_size=350,
        test_size=150,
    )

# =============================================================================
# SECTION 2: Baseline OOD Detection Methods
# =============================================================================
# Implementation of baseline methods for comparison:
# - Probability-based: MSP, Entropy, Margin, NLL-Max
# - Ensemble-based: Deep Ensemble variance/entropy/mutual information
# - Density-based: Isolation Forest, kNN, LOF, One-Class SVM
# - Distance-based: Mahalanobis, Leaf-KNN (tree embedding space)
# - Generative: GMM negative log-likelihood
# - Reconstruction: PCA reconstruction error


def train_mlp_ensemble(X_train, y_train, n_models, seed: int = 42, **kwargs) -> List[MLPClassifier]:
    """Train an ensemble of MLP classifiers with different random seeds for Deep Ensemble baseline."""
    models = []
    for i in range(n_models):
        mlp = MLPClassifier(**kwargs, random_state=seed + i)
        mlp.fit(X_train, y_train)
        models.append(mlp)
    return models

def _entropy_from_probs(probs: np.ndarray) -> np.ndarray:
    """Compute predictive entropy: -sum(p * log(p)). Higher = more uncertain."""
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def _margin_from_probs(probs: np.ndarray) -> np.ndarray:
    """Compute prediction margin: difference between top-2 class probabilities."""
    top1 = np.max(probs, axis=1)
    top2 = np.partition(probs, -2, axis=1)[:, -2]
    return top1 - top2


def _nllmax_from_probs(probs: np.ndarray) -> np.ndarray:
    """Compute negative log-likelihood of predicted class: -log(max_prob)."""
    return -np.log(np.clip(np.max(probs, axis=1), 1e-12, 1.0))

def deep_ensemble_scores(
    models: List[MLPClassifier],
    X_eval: np.ndarray,
    include_entropy: bool,
    include_mi: bool,
) -> Dict[str, np.ndarray]:
    """
    Compute Deep Ensemble uncertainty scores.

    Deep Ensembles aggregate predictions from multiple independently-trained networks.
    OOD samples typically show higher disagreement (variance) and higher entropy.

    Scores computed:
    - Variance: Mean variance of class probabilities across ensemble members
    - Entropy: Entropy of averaged probability distribution
    - Mutual Information: Total uncertainty minus expected data uncertainty
    """
    probs = np.array([m.predict_proba(X_eval) for m in models])  # (n_models, n_samples, n_classes)
    scores = {"baseline_deep_ens_var": np.mean(np.var(probs, axis=0), axis=1)}
    if include_entropy or include_mi:
        mean_probs = np.mean(probs, axis=0)  # Average predictions
        ent_mean = _entropy_from_probs(mean_probs)  # Entropy of mean
        if include_entropy:
            scores["baseline_deep_ens_entropy"] = ent_mean
        if include_mi:
            # Mutual Information = H(y|x) - E[H(y|x,w)] = Total - Aleatoric uncertainty
            ent_members = _entropy_from_probs(probs)
            scores["baseline_deep_ens_mi"] = ent_mean - np.mean(ent_members, axis=0)
    return scores


def _probability_baselines(probs: np.ndarray, suite_methods: set[str]) -> Dict[str, np.ndarray]:
    """Compute probability-based OOD scores from model predictions."""
    out: Dict[str, np.ndarray] = {}
    if "baseline_entropy" in suite_methods:
        out["baseline_entropy"] = _entropy_from_probs(probs)
    if "baseline_margin" in suite_methods:
        out["baseline_margin"] = _margin_from_probs(probs)
    if "baseline_nllmax" in suite_methods:
        out["baseline_nllmax"] = _nllmax_from_probs(probs)
    return out


def _measure_latency(func: Callable, *args, **kwargs) -> Tuple[Any, float]:
    """
    Measure function execution time and return result with per-sample latency.

    Returns:
        Tuple of (function_result, latency_ms_per_sample)
    """
    t0 = time.perf_counter()
    result = func(*args, **kwargs)
    dt = time.perf_counter() - t0
    n_samples = len(args[0]) if args else 1
    return result, (dt / max(n_samples, 1)) * 1000.0

def _clone_baseline_maps(
    baseline_scores: Dict[str, Dict[str, np.ndarray]],
    baseline_latencies: Dict[str, Dict[str, float]],
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, float]]]:
    """Create shallow copies of baseline score/latency dicts for model-specific modification."""
    return (
        {dtype: dict(scores) for dtype, scores in baseline_scores.items()},
        {dtype: dict(lat) for dtype, lat in baseline_latencies.items()},
    )

def _add_leafknn_scores(
    model_scores: Dict[str, Dict[str, np.ndarray]],
    model_latencies: Dict[str, Dict[str, float]],
    leaf_scores: Dict[str, np.ndarray],
    leaf_lat: Dict[str, float],
) -> None:
    """Merge Leaf-kNN scores into the model-specific score dictionaries."""
    for dtype in model_scores:
        if dtype in leaf_scores:
            model_scores[dtype]["baseline_leafknn"] = leaf_scores[dtype]
            model_latencies[dtype]["baseline_leafknn"] = leaf_lat[dtype]

def _load_benchmark_data(
    task_info: Dict[str, Any],
    seed: int,
    tabular_noise_scale: float,
    tabular_missing_rate: float,
) -> Tuple[np.ndarray, ...]:
    """Dynamically load benchmark data based on task configuration."""
    load_func = globals()[f"get_{task_info['benchmark']}_benchmark"]
    near_ood = task_info["mnist_near_ood"]  # Note: column name is shared for all benchmarks
    if task_info["benchmark"] == "mnist":
        return load_func(seed=seed, near_ood=near_ood)
    return load_func(
        seed=seed,
        near_ood=near_ood,
        near_noise_scale=tabular_noise_scale,
        near_missing_rate=tabular_missing_rate,
    )

def _make_eval_sets(
    X_id: np.ndarray,
    y_id: np.ndarray,
    X_ood_far: np.ndarray,
    y_ood_far: np.ndarray,
    X_ood_near: np.ndarray,
    y_ood_near: np.ndarray,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Package evaluation datasets into a dictionary for unified processing."""
    return {
        "ID": (X_id, y_id),          # In-distribution test set
        "Far_OOD": (X_ood_far, y_ood_far),    # Strong distribution shift
        "Near_OOD": (X_ood_near, y_ood_near),  # Subtle distribution shift
    }

def _prepare_deep_ensemble_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    eval_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    suite_methods: set[str],
    seed: int,
    benchmark: str,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, float]]]:
    scores = {dtype: {} for dtype in eval_sets}
    latencies = {dtype: {} for dtype in eval_sets}
    if not suite_methods.intersection(DEEP_ENSEMBLE_KEYS):
        return scores, latencies
    if len(np.unique(y_train)) < 2:
        warnings.warn("Deep ensemble skipped: training labels are single-class.")
        return scores, latencies

    print("   [Baseline] Training Deep Ensemble (MLP)...")
    ens_params = {"hidden_layer_sizes": (256, 128) if benchmark == "mnist" else (128, 64), "max_iter": 20}
    try:
        deep_models = train_mlp_ensemble(X_train, y_train, n_models=5, **ens_params, seed=seed)
    except Exception as exc:
        warnings.warn(f"Deep ensemble training skipped: {exc}")
        return scores, latencies

    include_deep_entropy = "baseline_deep_ens_entropy" in suite_methods
    include_deep_mi = "baseline_deep_ens_mi" in suite_methods
    for dtype, (X_eval, _) in eval_sets.items():
        score_dict, latency = _measure_latency(
            lambda x: deep_ensemble_scores(deep_models, x, include_deep_entropy, include_deep_mi),
            X_eval,
        )
        scores[dtype].update(score_dict)
        for key in score_dict:
            latencies[dtype][key] = latency
    return scores, latencies

def _prepare_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    eval_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    suite_methods: set[str],
    baseline_cfg: BaselineConfig,
    seed: int,
    n_jobs: int,
    benchmark: str,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, float]], Dict[str, Any]]:
    baseline_scores, baseline_latencies, baseline_meta = _fit_model_agnostic_baselines(
        X_train,
        y_train,
        eval_sets,
        suite_methods,
        baseline_cfg,
        seed,
        n_jobs,
        benchmark,
    )
    deep_scores, deep_latencies = _prepare_deep_ensemble_baselines(
        X_train,
        y_train,
        eval_sets,
        suite_methods,
        seed,
        benchmark,
    )
    for dtype in eval_sets:
        baseline_scores[dtype].update(deep_scores.get(dtype, {}))
        baseline_latencies[dtype].update(deep_latencies.get(dtype, {}))
    return baseline_scores, baseline_latencies, baseline_meta

def _fit_model_agnostic_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    eval_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    suite_methods: set[str],
    cfg: BaselineConfig,
    seed: int,
    n_jobs: int,
    benchmark: str,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, float]], Dict[str, Any]]:
    scores = {dtype: {} for dtype in eval_sets}
    latencies = {dtype: {} for dtype in eval_sets}
    meta = {"tabular_enabled": False, "subsample_used": None}

    if "baseline_iso" in suite_methods:
        print("   [Baseline] Training Isolation Forest...")
        iso = IsolationForest(n_estimators=100, n_jobs=n_jobs, random_state=seed).fit(X_train)
        for dtype, (X_eval, _) in eval_sets.items():
            s, lat = _measure_latency(iso.decision_function, X_eval)
            scores[dtype]["baseline_iso"] = s
            latencies[dtype]["baseline_iso"] = lat

    tabular_methods = suite_methods & BASELINE_TABULAR_METHODS
    if not tabular_methods:
        return scores, latencies, meta
    if benchmark == "mnist" and not cfg.include_mnist:
        return scores, latencies, meta

    meta["tabular_enabled"] = True
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    eval_scaled = {dtype: scaler.transform(X_eval) for dtype, (X_eval, _) in eval_sets.items()}

    X_sub = X_train_scaled
    y_sub = y_train
    subsample_used = len(X_sub)
    if cfg.subsample and cfg.subsample > 0 and len(X_train_scaled) > cfg.subsample:
        X_sub, y_sub = _sample_subset(X_train_scaled, y_train, cfg.subsample, seed)
        subsample_used = len(X_sub)
    meta["subsample_used"] = int(subsample_used)

    if "baseline_knn_dist" in suite_methods and subsample_used >= 1:
        print("   [Baseline] Fitting kNN distance...")
        k = int(max(1, min(cfg.knn_k, subsample_used)))
        knn = NearestNeighbors(n_neighbors=k, metric="minkowski", n_jobs=n_jobs).fit(X_sub)
        for dtype, X_eval in eval_scaled.items():
            s, lat = _measure_latency(lambda x: knn.kneighbors(x, n_neighbors=k)[0][:, -1], X_eval)
            scores[dtype]["baseline_knn_dist"] = s
            latencies[dtype]["baseline_knn_dist"] = lat

    if "baseline_lof" in suite_methods and subsample_used >= 3:
        print("   [Baseline] Fitting LOF...")
        n_neighbors = min(cfg.lof_neighbors, max(2, subsample_used - 1))
        try:
            lof = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True, n_jobs=n_jobs).fit(X_sub)
            for dtype, X_eval in eval_scaled.items():
                s, lat = _measure_latency(lof.score_samples, X_eval)
                scores[dtype]["baseline_lof"] = -s
                latencies[dtype]["baseline_lof"] = lat
        except Exception as exc:
            warnings.warn(f"LOF baseline skipped: {exc}")

    if "baseline_ocsvm" in suite_methods and subsample_used >= 2:
        print("   [Baseline] Fitting One-Class SVM...")
        try:
            ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=cfg.ocsvm_nu).fit(X_sub)
            for dtype, X_eval in eval_scaled.items():
                s, lat = _measure_latency(ocsvm.decision_function, X_eval)
                scores[dtype]["baseline_ocsvm"] = -s
                latencies[dtype]["baseline_ocsvm"] = lat
        except Exception as exc:
            warnings.warn(f"OCSVM baseline skipped: {exc}")

    if "baseline_maha" in suite_methods and subsample_used >= 2:
        print("   [Baseline] Fitting Mahalanobis distance...")
        try:
            lw = LedoitWolf().fit(X_sub)
            mean = lw.location_
            precision = lw.precision_
            for dtype, X_eval in eval_scaled.items():
                def _maha(x: np.ndarray) -> np.ndarray:
                    diff = x - mean
                    return np.einsum("ij,jk,ik->i", diff, precision, diff)
                s, lat = _measure_latency(_maha, X_eval)
                scores[dtype]["baseline_maha"] = s
                latencies[dtype]["baseline_maha"] = lat
        except Exception as exc:
            warnings.warn(f"Mahalanobis baseline skipped: {exc}")

    if "baseline_gmm_nll" in suite_methods and subsample_used >= 2:
        print("   [Baseline] Fitting Gaussian Mixture...")
        n_components = int(min(cfg.gmm_components, max(1, subsample_used - 1)))
        try:
            gmm = GaussianMixture(
                n_components=n_components,
                covariance_type="full",
                reg_covar=1e-6,
                random_state=seed,
            ).fit(X_sub)
            for dtype, X_eval in eval_scaled.items():
                s, lat = _measure_latency(gmm.score_samples, X_eval)
                scores[dtype]["baseline_gmm_nll"] = -s
                latencies[dtype]["baseline_gmm_nll"] = lat
        except Exception as exc:
            warnings.warn(f"GMM baseline skipped: {exc}")

    if "baseline_pca_recon" in suite_methods and subsample_used >= 2:
        print("   [Baseline] Fitting PCA reconstruction...")
        n_features = X_sub.shape[1]
        if cfg.pca_variance <= 1.0:
            n_components = float(cfg.pca_variance)
        else:
            n_components = int(min(cfg.pca_variance, n_features))
        try:
            pca = PCA(n_components=n_components, svd_solver="full", random_state=seed).fit(X_sub)
            for dtype, X_eval in eval_scaled.items():
                def _pca_recon(x: np.ndarray) -> np.ndarray:
                    recon = pca.inverse_transform(pca.transform(x))
                    return np.mean((x - recon) ** 2, axis=1)
                s, lat = _measure_latency(_pca_recon, X_eval)
                scores[dtype]["baseline_pca_recon"] = s
                latencies[dtype]["baseline_pca_recon"] = lat
        except Exception as exc:
            warnings.warn(f"PCA baseline skipped: {exc}")

    return scores, latencies, meta

def _fit_leaf_knn_baseline(
    base_model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    eval_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    cfg: BaselineConfig,
    seed: int,
    n_jobs: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    scores: Dict[str, np.ndarray] = {}
    latencies: Dict[str, float] = {}

    if not hasattr(base_model, "apply"):
        return scores, latencies

    X_leaf = X_train
    y_leaf = y_train
    if cfg.subsample and cfg.subsample > 0 and len(X_train) > cfg.subsample:
        X_leaf, y_leaf = _sample_subset(X_train, y_train, cfg.subsample, seed)

    if len(X_leaf) == 0:
        return scores, latencies

    leaf_train = base_model.apply(X_leaf)
    if leaf_train.ndim == 3:
        # GBM returns (n_samples, n_estimators, 1), squeeze last dimension
        if leaf_train.shape[-1] == 1:
            leaf_train = np.squeeze(leaf_train, axis=-1)
        else:
            # If last dimension is not 1, reshape to 2D by flattening appropriately
            leaf_train = leaf_train.reshape(leaf_train.shape[0], -1)
    leaf_train = leaf_train.astype(np.int64, copy=False)
    k = int(max(1, min(cfg.leafknn_k, len(leaf_train))))
    leaf_knn = NearestNeighbors(n_neighbors=k, metric="hamming", n_jobs=n_jobs).fit(leaf_train)

    for dtype, (X_eval, _) in eval_sets.items():
        leaf_eval = base_model.apply(X_eval)
        if leaf_eval.ndim == 3:
            # GBM returns (n_samples, n_estimators, 1), squeeze last dimension
            if leaf_eval.shape[-1] == 1:
                leaf_eval = np.squeeze(leaf_eval, axis=-1)
            else:
                # If last dimension is not 1, reshape to 2D by flattening appropriately
                leaf_eval = leaf_eval.reshape(leaf_eval.shape[0], -1)
        leaf_eval = leaf_eval.astype(np.int64, copy=False)
        s, lat = _measure_latency(lambda x: leaf_knn.kneighbors(x, n_neighbors=k)[0][:, -1], leaf_eval)
        scores[dtype] = s
        latencies[dtype] = lat

    return scores, latencies

# =============================================================================
# SECTION 3: Main Experiment Logic
# =============================================================================
# Orchestrates the experimental pipeline: benchmark iteration, model training,
# lazy inference evaluation, baseline computation, and metrics aggregation.


def _setup_benchmark_tasks(benchmark_filter: str, mnist_near: str, tabular_near: str) -> List[Dict]:
    """
    Create list of benchmark tasks based on command-line filters.

    Returns a list of task dictionaries, each specifying a benchmark and
    Near-OOD variant to evaluate. When 'all' is specified, expands to all variants.
    """
    mnist_variants = ["emnist", "rotated"] if mnist_near in ("all", None) else [mnist_near]
    tabular_variants = (
        ["permute", "noise", "missing", "subgroup"] if tabular_near in ("all", None) else [tabular_near]
    )

    tasks = []
    for name in (b for b in BENCHMARK_CHOICES if benchmark_filter is None or b == benchmark_filter):
        if name == "mnist":
            tasks.extend([{"benchmark": name, "mnist_near_ood": near} for near in mnist_variants])
        else:
            tasks.extend([{"benchmark": name, "mnist_near_ood": near} for near in tabular_variants])
    return tasks

def _run_evaluation(
    model_name: str,
    base_model: Any,
    lazy_model: Any,
    eval_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    baseline_scores: Dict[str, Dict[str, np.ndarray]],
    baseline_latencies: Dict[str, Dict[str, float]],
    suite_methods: set[str],
    run_info: Dict[str, Any],
    task_info: Dict[str, Any],
) -> List[pd.DataFrame]:
    """
    Evaluate trained model on ID/Far-OOD/Near-OOD test sets.

    Collects per-instance predictions, trajectory features (from lazy model),
    baseline scores, and latency measurements. Returns list of DataFrames
    (one per eval set) with all OOD score columns.
    """
    results = []
    ood_sources = {
        "mnist": {"ID": "mnist", "Far_OOD": "fashion_mnist", "Near_OOD": task_info["mnist_near_ood"]},
        "covertype": {"ID": "covertype_1-3", "Far_OOD": "covertype_4-7", "Near_OOD": task_info["mnist_near_ood"]},
        "higgs": {"ID": "higgs", "Far_OOD": "permuted", "Near_OOD": task_info["mnist_near_ood"]},
        "adult": {"ID": "adult", "Far_OOD": "held_out_subgroup", "Near_OOD": task_info["mnist_near_ood"]},
        "credit_default": {"ID": "credit_default", "Far_OOD": "held_out_subgroup", "Near_OOD": task_info["mnist_near_ood"]},
        "breast_cancer": {"ID": "breast_cancer", "Far_OOD": "held_out_subgroup", "Near_OOD": task_info["mnist_near_ood"]},
    }

    for dtype, (X_eval, y_eval) in eval_sets.items():
        print(f"      -> Evaluating {model_name} on {dtype}...")

        # Get trajectory features from lazy model (depth, volatility, flips, etc.)
        stats, latency_lazy = _measure_latency(lazy_model.predict_with_ood_stats, X_eval)
        # Get standard predictions from base model for MSP and probability-based baselines
        probs, latency_base = _measure_latency(base_model.predict_proba, X_eval)

        # RF-specific: compute tree-level ensemble variance baseline
        ens_var, latency_rf_ensvar = (0, 0)
        if model_name == "RF":
            tree_preds = [tree.predict_proba(X_eval) for tree in base_model.estimators_]
            ens_var, latency_rf_ensvar = _measure_latency(
                lambda p: np.mean(np.var(p, axis=0), axis=1),  # Mean variance across classes
                np.array(tree_preds)
            )

        # Build per-instance record with all OOD scores
        batch = {
            # Labels and predictions
            "is_ood": 0 if dtype == "ID" else 1,
            "y_true": y_eval if y_eval is not None else -1,
            "base_pred": base_model.classes_[np.argmax(probs, axis=1)],
            "lazy_pred": stats['y_pred'],
            # Trajectory-based OOD scores (our method)
            "lazy_depth_norm": stats['depths'] / base_model.n_estimators,  # Normalized stopping depth
            "lazy_volatility": stats['volatility'],  # Prediction instability during inference
            "lazy_flips": stats['flips'],  # Number of prediction changes
            "lazy_max_prob": stats['max_prob'],  # Final confidence at stopping point
            "lazy_rho_stop": stats.get("rho_stop", np.nan),  # Bayesian confidence (RF only)
            # Probability-based baseline
            "baseline_msp": np.max(probs, axis=1),  # Maximum Softmax Probability
            # Latency measurements (ms per sample)
            "latency_lazy_ms": latency_lazy,
            "latency_base_ms": latency_base,
            "latency_rf_ensvar_ms": latency_rf_ensvar,
            # Metadata
            "data_type": dtype,
            "ood_source": ood_sources[task_info["benchmark"]][dtype],
            "model": model_name,
            **run_info, **task_info
        }

        if model_name == "RF":
            batch["baseline_ens_var"] = ens_var  # Tree-level variance

        # Add probability-based baselines (entropy, margin, NLL)
        batch.update(_probability_baselines(probs, suite_methods))

        # Add model-agnostic baseline scores (kNN, IsoForest, etc.)
        base_scores = baseline_scores.get(dtype, {})
        for key, value in base_scores.items():
            batch[key] = value

        # Add latency measurements for baselines
        base_lat = baseline_latencies.get(dtype, {})
        for key, value in base_lat.items():
            latency_col = BASELINE_LATENCY_MAP.get(key)
            if latency_col:
                batch[latency_col] = value

        batch_df = pd.DataFrame(batch)
        results.append(batch_df)
    return results

def _concat_eval_results(eval_parts: List[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate evaluation result DataFrames from multiple eval sets."""
    if not eval_parts:
        return pd.DataFrame()
    return pd.concat(eval_parts, ignore_index=True)


def _save_instance_df(df: pd.DataFrame, out_path: Path) -> None:
    """Save per-instance results to compressed CSV for diagnostic analysis."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, compression="gzip" if out_path.name.endswith(".gz") else None)


def run_phase_2(
    benchmark_filter: str | None = None,
    mnist_near: str = "all",
    tabular_near: str = "permute",
    tabular_noise_scale: float = 0.5,
    tabular_missing_rate: float = 0.1,
    runs: int = 30,
    outdir: Path | None = None,
    timestamp: str | None = None,
    lazy_params: LazyParams | None = None,
    baseline_cfg: BaselineConfig | None = None,
    fusion_cfg: FusionAblationConfig | None = None,
    n_jobs: int = 16,
    op_cfg: OperatingPointConfig | None = None,
    save_instances: bool = False,
    save_instances_runs: int = 3,
) -> Dict[str, Any]:
    """
    Execute the main OOD detection experimental protocol.

    This function orchestrates:
    1. Data loading for each benchmark/Near-OOD combination
    2. Baseline method training (IsolationForest, kNN, Deep Ensemble, etc.)
    3. Tree model training (RF, GBM) with lazy inference wrappers
    4. Evaluation on ID/Far-OOD/Near-OOD test sets
    5. Metrics computation (AUROC, FPR@95%TPR) and aggregation
    6. Optional operating-point analysis and instance-level diagnostics

    Args:
        benchmark_filter: Run only this benchmark from BENCHMARK_CHOICES
        mnist_near: Near-OOD variant for MNIST ('emnist', 'rotated', 'all')
        tabular_near: Near-OOD variant for tabular ('permute', 'noise', 'missing', 'subgroup', 'all')
        tabular_noise_scale: Noise scale for 'noise' Near-OOD
        tabular_missing_rate: Missingness rate for 'missing' Near-OOD
        runs: Number of independent runs with different seeds
        outdir: Output directory (auto-generated if None)
        timestamp: Timestamp string for output naming
        lazy_params: LazyRF/LazyGBM hyperparameters
        baseline_cfg: Baseline method configuration
        fusion_cfg: Held-out fusion/ablation configuration (None to skip)
        n_jobs: Parallelism for sklearn models
        op_cfg: Operating-point analysis configuration (None to skip)
        save_instances: Whether to save per-instance diagnostic files
        save_instances_runs: How many runs to save instance data for

    Returns:
        Metadata dictionary with file paths to all generated outputs
    """
    print("=" * 50)
    print("   Running OOD Detection Protocol via Lazy Inference")
    print("=" * 50)

    timestamp = timestamp or datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    outdir = outdir or _make_outdir(None, timestamp, bundle=True)
    lazy_params = lazy_params or LazyParams()
    baseline_cfg = baseline_cfg or BaselineConfig()
    suite_methods = _baseline_suite_methods(baseline_cfg.suite)
    n_jobs = _resolve_n_jobs(n_jobs)

    benchmark_tasks = _setup_benchmark_tasks(benchmark_filter, mnist_near, tabular_near)
    metrics_parts: List[pd.DataFrame] = []
    fusion_parts: List[pd.DataFrame] = []
    op_parts: List[pd.DataFrame] = []
    saved_instance_files: List[str] = []
    baseline_meta_records: List[Dict[str, Any]] = []

    for run_idx in range(runs):
        run_info = {"run_id": run_idx + 1, "run_seed": 42 + run_idx}
        print(f"\n>>> Run {run_info['run_id']}/{runs} (seed={run_info['run_seed']}) <<<")

        for task_info in benchmark_tasks:
            bench_label = f"{task_info['benchmark']} (near_ood={task_info['mnist_near_ood']})"
            print(f"\n>>> Benchmark: {bench_label} <<<")

            # Load Data
            data = _load_benchmark_data(
                task_info,
                run_info["run_seed"],
                tabular_noise_scale,
                tabular_missing_rate,
            )
            X_train, y_train, X_id, y_id, X_ood_far, y_ood_far, X_ood_near, y_ood_near = data
            eval_sets = _make_eval_sets(X_id, y_id, X_ood_far, y_ood_far, X_ood_near, y_ood_near)

            # Train Model-Agnostic Baselines
            baseline_scores, baseline_latencies, baseline_meta = _prepare_baselines(
                X_train,
                y_train,
                eval_sets,
                suite_methods,
                baseline_cfg,
                run_info["run_seed"],
                n_jobs,
                task_info["benchmark"],
            )

            if run_info["run_id"] == 1:
                baseline_meta_records.append(
                    {
                        "benchmark": task_info["benchmark"],
                        "mnist_near_ood": task_info["mnist_near_ood"],
                        "suite": baseline_cfg.suite,
                        **baseline_meta,
                    }
                )

            # Model-Specific Loop
            models_config = [
                ("RF", RandomForestClassifier(n_estimators=100, n_jobs=n_jobs, random_state=run_info["run_seed"])),
                ("GBM", GradientBoostingClassifier(n_estimators=100, random_state=run_info["run_seed"])),
            ]
            for model_name, base_model in models_config:
                print(f"   [Model] Training {model_name} on ID data...")
                base_model.fit(X_train, y_train)
                
                if model_name == "RF":
                    lazy_model = LazyRFClassifier(
                        base_model,
                        alpha_stop=lazy_params.rf_alpha_stop,
                        t_min=lazy_params.rf_t_min,
                        block_size=lazy_params.rf_block_size,
                        prior=lazy_params.rf_prior,
                    ).fit(X_train, y_train)
                else:
                    lazy_model = LazyGBMClassifier(
                        base_model,
                        t_min=lazy_params.gbm_t_min,
                        gamma=lazy_params.gbm_gamma,
                        check_every=lazy_params.gbm_check_every,
                    ).fit(X_train, y_train)

                model_scores, model_latencies = _clone_baseline_maps(baseline_scores, baseline_latencies)

                if "baseline_leafknn" in suite_methods:
                    leaf_scores, leaf_lat = _fit_leaf_knn_baseline(
                        base_model,
                        X_train,
                        y_train,
                        eval_sets,
                        baseline_cfg,
                        run_info["run_seed"],
                        n_jobs,
                    )
                    _add_leafknn_scores(model_scores, model_latencies, leaf_scores, leaf_lat)

                task_results = _concat_eval_results(
                    _run_evaluation(
                        model_name,
                        base_model,
                        lazy_model,
                        eval_sets,
                        model_scores,
                        model_latencies,
                        suite_methods,
                        run_info,
                        task_info,
                    )
                )

                if save_instances and run_info["run_id"] <= save_instances_runs:
                    near_tag = str(task_info.get("mnist_near_ood", "none")).replace("/", "_")
                    instance_path = (
                        outdir
                        / "instances"
                        / f"phase2_instances_{task_info['benchmark']}_{model_name}_{near_tag}_run{run_info['run_id']}_{timestamp}.csv.gz"
                    )
                    _save_instance_df(task_results, instance_path)
                    saved_instance_files.append(str(instance_path))

                metrics_parts.append(compute_ood_metrics(task_results))
                if fusion_cfg is not None:
                    fusion_parts.append(compute_fusion_ablation_metrics(task_results, fusion_cfg))
                if op_cfg is not None:
                    op_parts.append(compute_operating_points(task_results, op_cfg))

    metrics_summary_path, across_path = summarize_and_save_reports(metrics_parts, outdir, timestamp)
    fusion_summary_path = None
    fusion_across_path = None
    fusion_gain_pairs_path = None
    fusion_gain_summary_path = None
    if fusion_cfg is not None and fusion_parts:
        fusion_summary_path, fusion_across_path = summarize_and_save_reports(
            fusion_parts,
            outdir,
            timestamp,
            prefix="fusion_ablation_metrics",
        )
        fusion_gain_pairs_path, fusion_gain_summary_path = summarize_fusion_gain_reports(
            fusion_parts,
            outdir,
            timestamp,
        )
    op_summary_path = None
    op_across_path = None
    op_priors_path = None
    op_priors_across_path = None
    if op_cfg is not None and op_parts:
        op_df = pd.concat(op_parts, ignore_index=True)
        op_summary_path = outdir / f"phase2_operating_points_summary_{timestamp}.csv"
        op_df.to_csv(op_summary_path, index=False)

        op_across = summarize_operating_points(
            op_df,
            group_cols=[
                "benchmark",
                "model",
                "mnist_near_ood",
                "scheme",
                "train_ood_type",
                "test_ood_type",
                "target_fpr",
                "method",
            ],
            metric_cols=["threshold", "id_fpr_cal", "id_fpr_eval", "ood_tpr_cal", "ood_tpr_eval"],
        )
        op_across_path = outdir / f"phase2_operating_points_across_runs_{timestamp}.csv"
        op_across.to_csv(op_across_path, index=False)

        op_priors = expand_operating_points_with_priors(op_df, op_cfg.priors)
        op_priors_path = outdir / f"phase2_operating_points_priors_{timestamp}.csv"
        op_priors.to_csv(op_priors_path, index=False)

        op_priors_across = summarize_operating_points(
            op_priors,
            group_cols=[
                "benchmark",
                "model",
                "mnist_near_ood",
                "scheme",
                "train_ood_type",
                "test_ood_type",
                "target_fpr",
                "ood_prior",
                "method",
            ],
            metric_cols=["alarm_rate", "false_alarm_rate_stream", "missed_ood_rate_stream", "precision_alarm"],
        )
        op_priors_across_path = outdir / f"phase2_operating_points_priors_across_runs_{timestamp}.csv"
        op_priors_across.to_csv(op_priors_across_path, index=False)
    meta = {
        "timestamp": timestamp,
        "outdir": str(outdir),
        "benchmark_filter": benchmark_filter,
        "mnist_near": mnist_near,
        "tabular_near": tabular_near,
        "tabular_noise_scale": tabular_noise_scale,
        "tabular_missing_rate": tabular_missing_rate,
        "runs": runs,
        "lazy_params": lazy_params.__dict__,
        "baseline_config": baseline_cfg.__dict__,
        "fusion_config": (fusion_cfg.__dict__ if fusion_cfg is not None else None),
        "baseline_suite_methods": sorted(suite_methods),
        "baseline_subsample_records": baseline_meta_records,
        "n_jobs": n_jobs,
        "operating_point_cfg": (op_cfg.__dict__ if op_cfg is not None else None),
        "saved_instance_files": saved_instance_files,
        "metrics_summary": str(metrics_summary_path),
        "metrics_across_runs": str(across_path),
        "fusion_ablation_summary": str(fusion_summary_path) if fusion_summary_path else None,
        "fusion_ablation_across_runs": str(fusion_across_path) if fusion_across_path else None,
        "fusion_gain_pairs": str(fusion_gain_pairs_path) if fusion_gain_pairs_path else None,
        "fusion_gain_summary": str(fusion_gain_summary_path) if fusion_gain_summary_path else None,
        "operating_points_summary": str(op_summary_path) if op_summary_path else None,
        "operating_points_across_runs": str(op_across_path) if op_across_path else None,
        "operating_points_priors": str(op_priors_path) if op_priors_path else None,
        "operating_points_priors_across_runs": str(op_priors_across_path) if op_priors_across_path else None,
    }
    _write_json(outdir / f"phase2_run_metadata_{timestamp}.json", meta)
    print("\n>>> Experiment Complete. <<<")
    return meta

def _load_instance_files(paths: List[str]) -> pd.DataFrame:
    """Load and concatenate per-instance CSV files from multiple runs."""
    dfs = []
    for p in paths:
        dfs.append(pd.read_csv(p))
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def analyze_diagnostics(instance_paths: List[str], outdir: Path, timestamp: str) -> Dict[str, str]:
    """
    Run diagnostic analyses on saved per-instance data.

    Produces three analysis outputs:
    1. Feature Separation: Kolmogorov-Smirnov tests and Cohen's d for trajectory
       features (depth, volatility, flips) between ID and OOD distributions.
    2. Depth Summary: Statistics on early-stopping depth by data_type.
    3. Transfer Probe: Logistic regression trained on trajectory features to
       test Far↔Near transferability of OOD detection.

    Args:
        instance_paths: Paths to saved instance CSV files
        outdir: Output directory for analysis CSVs
        timestamp: Timestamp for file naming

    Returns:
        Dictionary mapping analysis name to output file path
    """
    df = _load_instance_files(instance_paths)
    if df.empty:
        raise ValueError("No instance data to analyze. Re-run with --save-instances.")

    # Ensure required columns exist
    required = {
        "benchmark",
        "model",
        "mnist_near_ood",
        "data_type",
        "is_ood",
        "lazy_depth_norm",
        "lazy_volatility",
        "lazy_flips",
        "lazy_rho_stop",
        "lazy_max_prob",
        "baseline_msp",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Instance data missing columns: {missing}")

    group_cols = ["benchmark", "model", "mnist_near_ood"]
    features = ["lazy_depth_norm", "lazy_volatility", "lazy_flips", "lazy_rho_stop", "lazy_max_prob"]

    # E1: feature separation (ID vs OOD type)
    sep_rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        for ood_type in ("Far_OOD", "Near_OOD"):
            id_mask = g["data_type"] == "ID"
            ood_mask = g["data_type"] == ood_type
            if not id_mask.any() or not ood_mask.any():
                continue
            for feat in features:
                x = g.loc[id_mask, feat].to_numpy(dtype=float)
                y = g.loc[ood_mask, feat].to_numpy(dtype=float)
                x = x[np.isfinite(x)]
                y = y[np.isfinite(y)]
                if len(x) < 20 or len(y) < 20:
                    continue
                ks = ks_2samp(x, y, alternative="two-sided")
                sep_rows.append(
                    {
                        "benchmark": keys[0],
                        "model": keys[1],
                        "mnist_near_ood": keys[2],
                        "ood_type": ood_type,
                        "feature": feat,
                        "id_mean": float(np.mean(x)),
                        "ood_mean": float(np.mean(y)),
                        "id_std": float(np.std(x)),
                        "ood_std": float(np.std(y)),
                        "cohens_d(ood-id)": _cohens_d(x, y),
                        "ks_stat": float(ks.statistic),
                        "ks_pvalue": float(ks.pvalue),
                    }
                )
    sep_df = pd.DataFrame(sep_rows).sort_values(["benchmark", "model", "mnist_near_ood", "ood_type", "feature"])
    sep_path = outdir / f"phase2_diagnostics_feature_separation_{timestamp}.csv"
    sep_df.to_csv(sep_path, index=False)

    # E2: early-exit summary
    depth_df = (
        df.groupby(group_cols + ["data_type"], dropna=False)
        .agg(
            n=("lazy_depth_norm", "size"),
            depth_mean=("lazy_depth_norm", "mean"),
            depth_median=("lazy_depth_norm", "median"),
            depth_p90=("lazy_depth_norm", lambda s: float(np.quantile(s, 0.9))),
        )
        .reset_index()
        .sort_values(group_cols + ["data_type"])
    )
    depth_path = outdir / f"phase2_diagnostics_depth_summary_{timestamp}.csv"
    depth_df.to_csv(depth_path, index=False)

    # E5: Far<->Near transfer with a simple probe (logistic regression)
    probe_rows = []
    probe_features = ["lazy_depth_norm", "lazy_volatility", "lazy_flips", "lazy_rho_stop", "lazy_max_prob"]
    for keys, g in df.groupby(group_cols, dropna=False):
        g = g.copy()
        for train_ood, test_ood in (("Far_OOD", "Near_OOD"), ("Near_OOD", "Far_OOD")):
            train = g[g["data_type"].isin(("ID", train_ood))]
            test = g[g["data_type"].isin(("ID", test_ood))]
            if train.empty or test.empty:
                continue
            X_train = train[probe_features].to_numpy(dtype=float)
            y_train = train["is_ood"].to_numpy(dtype=int)
            X_test = test[probe_features].to_numpy(dtype=float)
            y_test = test["is_ood"].to_numpy(dtype=int)

            # Drop rows with any NaNs
            tr_ok = np.isfinite(X_train).all(axis=1)
            te_ok = np.isfinite(X_test).all(axis=1)
            X_train, y_train = X_train[tr_ok], y_train[tr_ok]
            X_test, y_test = X_test[te_ok], y_test[te_ok]
            if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
                continue

            scaler = StandardScaler().fit(X_train)
            X_train = scaler.transform(X_train)
            X_test = scaler.transform(X_test)

            clf = LogisticRegression(max_iter=1000, solver="lbfgs")
            clf.fit(X_train, y_train)
            score = clf.predict_proba(X_test)[:, 1]
            auroc = safe_auroc(y_test, score)
            fpr95 = fpr_at_tpr(y_test, score) if np.isfinite(auroc) else np.nan

            # Baselines on the same test split
            msp_score = -test.loc[te_ok, "baseline_msp"].to_numpy(dtype=float)
            lazy_conf = -test.loc[te_ok, "lazy_max_prob"].to_numpy(dtype=float)
            auroc_msp = safe_auroc(y_test, msp_score)
            auroc_lazy = safe_auroc(y_test, lazy_conf)
            fpr95_msp = fpr_at_tpr(y_test, msp_score) if np.isfinite(auroc_msp) else np.nan
            fpr95_lazy = fpr_at_tpr(y_test, lazy_conf) if np.isfinite(auroc_lazy) else np.nan

            probe_rows.append(
                {
                    "benchmark": keys[0],
                    "model": keys[1],
                    "mnist_near_ood": keys[2],
                    "train_ood": train_ood,
                    "test_ood": test_ood,
                    "probe": "LogReg(TrajectoryVector+MaxProb)",
                    "auroc": auroc,
                    "fpr95": fpr95,
                    "baseline_msp_auroc": auroc_msp,
                    "baseline_msp_fpr95": fpr95_msp,
                    "maxprob_lazy_auroc": auroc_lazy,
                    "maxprob_lazy_fpr95": fpr95_lazy,
                    "n_train": len(y_train),
                    "n_test": len(y_test),
                }
            )
    probe_df = pd.DataFrame(probe_rows).sort_values(["benchmark", "model", "mnist_near_ood", "train_ood", "test_ood"])
    probe_path = outdir / f"phase2_diagnostics_transfer_probe_{timestamp}.csv"
    probe_df.to_csv(probe_path, index=False)

    return {"feature_separation": str(sep_path), "depth_summary": str(depth_path), "transfer_probe": str(probe_path)}

def run_threshold_sweep(
    benchmark_filter: str | None,
    mnist_near: str,
    tabular_near: str,
    tabular_noise_scale: float,
    tabular_missing_rate: float,
    outdir: Path,
    timestamp: str,
    rf_alpha_stops: List[float],
    gbm_gammas: List[float],
    gbm_check_everys: List[int],
    gbm_gamma_for_check_sweep: float = 3.0,
    baseline_cfg: BaselineConfig | None = None,
    n_jobs: int = 16,
    runs: int = 1,
) -> Path:
    """
    Sweep over early-stopping hyperparameters to produce accuracy-efficiency trade-off data.

    For each (benchmark, model, hyperparameter_value) combination, records:
    - OOD detection metrics (AUROC, FPR@95%TPR)
    - Mean stopping depth for ID and OOD samples
    - Inference latency per sample

    This enables analysis of the trade-off between computational savings (early stopping)
    and OOD detection performance.

    Args:
        rf_alpha_stops: Alpha confidence thresholds to sweep for LazyRF
        gbm_gammas: Margin multipliers to sweep for LazyGBM
        gbm_check_everys: GBM block-check intervals to sweep for lazy stopping
        gbm_gamma_for_check_sweep: Fixed gamma used when sweeping GBM block checking
        runs: Number of runs per configuration (averaged)

    Returns:
        Path to the sweep results CSV file
    """
    sweep_rows = []
    tasks = _setup_benchmark_tasks(benchmark_filter, mnist_near, tabular_near)
    baseline_cfg = baseline_cfg or BaselineConfig()
    suite_methods = _baseline_suite_methods(baseline_cfg.suite)
    n_jobs = _resolve_n_jobs(n_jobs)

    def _summ_depth(pair: pd.DataFrame, dtype: str) -> float:
        v = pair.loc[pair["data_type"] == dtype, "lazy_depth_norm"].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        return float(np.mean(v)) if len(v) else np.nan

    for run_idx in range(runs):
        run_info = {"run_id": run_idx + 1, "run_seed": 4242 + run_idx}
        for task_info in tasks:
            data = _load_benchmark_data(
                task_info,
                run_info["run_seed"],
                tabular_noise_scale,
                tabular_missing_rate,
            )
            X_train, y_train, X_id, y_id, X_ood_far, y_ood_far, X_ood_near, y_ood_near = data
            eval_sets = _make_eval_sets(X_id, y_id, X_ood_far, y_ood_far, X_ood_near, y_ood_near)

            baseline_scores, baseline_latencies, _baseline_meta = _prepare_baselines(
                X_train,
                y_train,
                eval_sets,
                suite_methods,
                baseline_cfg,
                run_info["run_seed"],
                n_jobs,
                task_info["benchmark"],
            )

            # RF sweep
            base_rf = RandomForestClassifier(n_estimators=100, n_jobs=n_jobs, random_state=run_info["run_seed"])
            base_rf.fit(X_train, y_train)
            leaf_scores = {}
            leaf_lat = {}
            if "baseline_leafknn" in suite_methods:
                leaf_scores, leaf_lat = _fit_leaf_knn_baseline(
                    base_rf,
                    X_train,
                    y_train,
                    eval_sets,
                    baseline_cfg,
                    run_info["run_seed"],
                    n_jobs,
                )
            for alpha in rf_alpha_stops:
                lazy_rf = LazyRFClassifier(base_rf, alpha_stop=float(alpha)).fit(X_train, y_train)
                model_scores, model_latencies = _clone_baseline_maps(baseline_scores, baseline_latencies)
                _add_leafknn_scores(model_scores, model_latencies, leaf_scores, leaf_lat)
                inst = _concat_eval_results(
                    _run_evaluation(
                        "RF",
                        base_rf,
                        lazy_rf,
                        eval_sets,
                        model_scores,
                        model_latencies,
                        suite_methods,
                        run_info,
                        task_info,
                    )
                )
                m = compute_ood_metrics(inst)
                for ood_type in ("Far_OOD", "Near_OOD"):
                    pair = inst[inst["data_type"].isin(("ID", ood_type))]
                    depth_id = _summ_depth(pair, "ID")
                    depth_ood = _summ_depth(pair, ood_type)
                    for _, row in m[m["ood_type"] == ood_type].iterrows():
                        sweep_rows.append(
                            {
                                "run_id": run_info["run_id"],
                                "run_seed": run_info["run_seed"],
                                "benchmark": row["benchmark"],
                                "model": "RF",
                                "mnist_near_ood": row["mnist_near_ood"],
                                "ood_type": ood_type,
                                "sweep_param": "rf_alpha_stop",
                                "sweep_value": float(alpha),
                                "gbm_gamma": np.nan,
                                "gbm_check_every": np.nan,
                                "method": row["method"],
                                "auroc": row["auroc"],
                                "fpr95": row["fpr95"],
                                "latency_ms_per_instance": row["latency_ms_per_instance"],
                                "mean_depth_id": depth_id,
                                "mean_depth_ood": depth_ood,
                            }
                        )

            # GBM sweep
            base_gbm = GradientBoostingClassifier(n_estimators=100, random_state=run_info["run_seed"])
            base_gbm.fit(X_train, y_train)
            leaf_scores = {}
            leaf_lat = {}
            if "baseline_leafknn" in suite_methods:
                leaf_scores, leaf_lat = _fit_leaf_knn_baseline(
                    base_gbm,
                    X_train,
                    y_train,
                    eval_sets,
                    baseline_cfg,
                    run_info["run_seed"],
                    n_jobs,
                )
            for gamma in gbm_gammas:
                lazy_gbm = LazyGBMClassifier(base_gbm, gamma=float(gamma), check_every=1).fit(X_train, y_train)
                model_scores, model_latencies = _clone_baseline_maps(baseline_scores, baseline_latencies)
                _add_leafknn_scores(model_scores, model_latencies, leaf_scores, leaf_lat)
                inst = _concat_eval_results(
                    _run_evaluation(
                        "GBM",
                        base_gbm,
                        lazy_gbm,
                        eval_sets,
                        model_scores,
                        model_latencies,
                        suite_methods,
                        run_info,
                        task_info,
                    )
                )
                m = compute_ood_metrics(inst)
                for ood_type in ("Far_OOD", "Near_OOD"):
                    pair = inst[inst["data_type"].isin(("ID", ood_type))]
                    depth_id = _summ_depth(pair, "ID")
                    depth_ood = _summ_depth(pair, ood_type)
                    for _, row in m[m["ood_type"] == ood_type].iterrows():
                        sweep_rows.append(
                            {
                                "run_id": run_info["run_id"],
                                "run_seed": run_info["run_seed"],
                                "benchmark": row["benchmark"],
                                "model": "GBM",
                                "mnist_near_ood": row["mnist_near_ood"],
                                "ood_type": ood_type,
                                "sweep_param": "gbm_gamma",
                                "sweep_value": float(gamma),
                                "gbm_gamma": float(gamma),
                                "gbm_check_every": 1,
                                "method": row["method"],
                                "auroc": row["auroc"],
                                "fpr95": row["fpr95"],
                                "latency_ms_per_instance": row["latency_ms_per_instance"],
                                "mean_depth_id": depth_id,
                                "mean_depth_ood": depth_ood,
                            }
                        )

            for check_every in gbm_check_everys:
                check_every = int(max(1, check_every))
                lazy_gbm = LazyGBMClassifier(
                    base_gbm,
                    gamma=float(gbm_gamma_for_check_sweep),
                    check_every=check_every,
                ).fit(X_train, y_train)
                model_scores, model_latencies = _clone_baseline_maps(baseline_scores, baseline_latencies)
                _add_leafknn_scores(model_scores, model_latencies, leaf_scores, leaf_lat)
                inst = _concat_eval_results(
                    _run_evaluation(
                        "GBM",
                        base_gbm,
                        lazy_gbm,
                        eval_sets,
                        model_scores,
                        model_latencies,
                        suite_methods,
                        run_info,
                        task_info,
                    )
                )
                m = compute_ood_metrics(inst)
                for ood_type in ("Far_OOD", "Near_OOD"):
                    pair = inst[inst["data_type"].isin(("ID", ood_type))]
                    depth_id = _summ_depth(pair, "ID")
                    depth_ood = _summ_depth(pair, ood_type)
                    for _, row in m[m["ood_type"] == ood_type].iterrows():
                        sweep_rows.append(
                            {
                                "run_id": run_info["run_id"],
                                "run_seed": run_info["run_seed"],
                                "benchmark": row["benchmark"],
                                "model": "GBM",
                                "mnist_near_ood": row["mnist_near_ood"],
                                "ood_type": ood_type,
                                "sweep_param": "gbm_check_every",
                                "sweep_value": check_every,
                                "gbm_gamma": float(gbm_gamma_for_check_sweep),
                                "gbm_check_every": check_every,
                                "method": row["method"],
                                "auroc": row["auroc"],
                                "fpr95": row["fpr95"],
                                "latency_ms_per_instance": row["latency_ms_per_instance"],
                                "mean_depth_id": depth_id,
                                "mean_depth_ood": depth_ood,
                            }
                        )

    sweep_df = pd.DataFrame(sweep_rows).sort_values(
        ["benchmark", "model", "mnist_near_ood", "ood_type", "sweep_param", "sweep_value", "method"]
    )
    out_path = outdir / f"phase2_tradeoff_sweep_{timestamp}.csv"
    sweep_df.to_csv(out_path, index=False)
    print(f"Saved threshold sweep to '{out_path}'")
    return out_path


def run_model_hparam_sweep(
    benchmark_filter: str | None,
    mnist_near: str,
    tabular_near: str,
    tabular_noise_scale: float,
    tabular_missing_rate: float,
    outdir: Path,
    timestamp: str,
    rf_n_estimators: List[int],
    rf_max_depths: List[int | None],
    gbm_n_estimators: List[int],
    gbm_learning_rates: List[float],
    gbm_max_depths: List[int],
    lazy_params: LazyParams | None = None,
    baseline_cfg: BaselineConfig | None = None,
    n_jobs: int = 16,
    runs: int = 1,
) -> Tuple[Path, Path]:
    """
    Sweep base-model hyperparameters to test robustness of OOD conclusions.

    The lazy stopping configuration is held fixed while the underlying RF and
    GBM models vary in size and tree complexity.
    """
    sweep_rows = []
    tasks = _setup_benchmark_tasks(benchmark_filter, mnist_near, tabular_near)
    baseline_cfg = baseline_cfg or BaselineConfig()
    lazy_params = lazy_params or LazyParams()
    suite_methods = _baseline_suite_methods(baseline_cfg.suite)
    n_jobs = _resolve_n_jobs(n_jobs)

    def _summ_depth(pair: pd.DataFrame, dtype: str) -> float:
        v = pair.loc[pair["data_type"] == dtype, "lazy_depth_norm"].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        return float(np.mean(v)) if len(v) else np.nan

    def _append_rows(
        inst: pd.DataFrame,
        metrics_df: pd.DataFrame,
        model_name: str,
        task_info: Dict[str, Any],
        run_info: Dict[str, int],
        model_n_estimators: int,
        model_max_depth: int | None,
        model_learning_rate: float | None,
    ) -> None:
        for ood_type in ("Far_OOD", "Near_OOD"):
            pair = inst[inst["data_type"].isin(("ID", ood_type))]
            depth_id = _summ_depth(pair, "ID")
            depth_ood = _summ_depth(pair, ood_type)
            for _, row in metrics_df[metrics_df["ood_type"] == ood_type].iterrows():
                sweep_rows.append(
                    {
                        "run_id": run_info["run_id"],
                        "run_seed": run_info["run_seed"],
                        "benchmark": task_info["benchmark"],
                        "model": model_name,
                        "mnist_near_ood": task_info["mnist_near_ood"],
                        "ood_type": ood_type,
                        "method": row["method"],
                        "auroc": row["auroc"],
                        "fpr95": row["fpr95"],
                        "latency_ms_per_instance": row["latency_ms_per_instance"],
                        "mean_depth_id": depth_id,
                        "mean_depth_ood": depth_ood,
                        "model_n_estimators": int(model_n_estimators),
                        "model_max_depth": (np.nan if model_max_depth is None else int(model_max_depth)),
                        "model_learning_rate": (np.nan if model_learning_rate is None else float(model_learning_rate)),
                        "rf_alpha_stop": (float(lazy_params.rf_alpha_stop) if model_name == "RF" else np.nan),
                        "gbm_gamma": (float(lazy_params.gbm_gamma) if model_name == "GBM" else np.nan),
                        "gbm_check_every": (int(lazy_params.gbm_check_every) if model_name == "GBM" else np.nan),
                    }
                )

    for run_idx in range(runs):
        run_info = {"run_id": run_idx + 1, "run_seed": 5252 + run_idx}
        for task_info in tasks:
            data = _load_benchmark_data(
                task_info,
                run_info["run_seed"],
                tabular_noise_scale,
                tabular_missing_rate,
            )
            X_train, y_train, X_id, y_id, X_ood_far, y_ood_far, X_ood_near, y_ood_near = data
            eval_sets = _make_eval_sets(X_id, y_id, X_ood_far, y_ood_far, X_ood_near, y_ood_near)

            baseline_scores, baseline_latencies, _baseline_meta = _prepare_baselines(
                X_train,
                y_train,
                eval_sets,
                suite_methods,
                baseline_cfg,
                run_info["run_seed"],
                n_jobs,
                task_info["benchmark"],
            )

            for n_estimators, max_depth in product(rf_n_estimators, rf_max_depths):
                base_rf = RandomForestClassifier(
                    n_estimators=int(n_estimators),
                    max_depth=max_depth,
                    n_jobs=n_jobs,
                    random_state=run_info["run_seed"],
                )
                base_rf.fit(X_train, y_train)
                lazy_rf = LazyRFClassifier(
                    base_rf,
                    alpha_stop=lazy_params.rf_alpha_stop,
                    t_min=lazy_params.rf_t_min,
                    block_size=lazy_params.rf_block_size,
                    prior=lazy_params.rf_prior,
                ).fit(X_train, y_train)

                model_scores, model_latencies = _clone_baseline_maps(baseline_scores, baseline_latencies)
                if "baseline_leafknn" in suite_methods:
                    leaf_scores, leaf_lat = _fit_leaf_knn_baseline(
                        base_rf,
                        X_train,
                        y_train,
                        eval_sets,
                        baseline_cfg,
                        run_info["run_seed"],
                        n_jobs,
                    )
                    _add_leafknn_scores(model_scores, model_latencies, leaf_scores, leaf_lat)

                inst = _concat_eval_results(
                    _run_evaluation(
                        "RF",
                        base_rf,
                        lazy_rf,
                        eval_sets,
                        model_scores,
                        model_latencies,
                        suite_methods,
                        run_info,
                        task_info,
                    )
                )
                metrics_df = compute_ood_metrics(inst)
                _append_rows(inst, metrics_df, "RF", task_info, run_info, int(n_estimators), max_depth, None)

            for n_estimators, learning_rate, max_depth in product(
                gbm_n_estimators,
                gbm_learning_rates,
                gbm_max_depths,
            ):
                base_gbm = GradientBoostingClassifier(
                    n_estimators=int(n_estimators),
                    learning_rate=float(learning_rate),
                    max_depth=int(max_depth),
                    random_state=run_info["run_seed"],
                )
                base_gbm.fit(X_train, y_train)
                lazy_gbm = LazyGBMClassifier(
                    base_gbm,
                    t_min=lazy_params.gbm_t_min,
                    gamma=lazy_params.gbm_gamma,
                    check_every=lazy_params.gbm_check_every,
                ).fit(X_train, y_train)

                model_scores, model_latencies = _clone_baseline_maps(baseline_scores, baseline_latencies)
                if "baseline_leafknn" in suite_methods:
                    leaf_scores, leaf_lat = _fit_leaf_knn_baseline(
                        base_gbm,
                        X_train,
                        y_train,
                        eval_sets,
                        baseline_cfg,
                        run_info["run_seed"],
                        n_jobs,
                    )
                    _add_leafknn_scores(model_scores, model_latencies, leaf_scores, leaf_lat)

                inst = _concat_eval_results(
                    _run_evaluation(
                        "GBM",
                        base_gbm,
                        lazy_gbm,
                        eval_sets,
                        model_scores,
                        model_latencies,
                        suite_methods,
                        run_info,
                        task_info,
                    )
                )
                metrics_df = compute_ood_metrics(inst)
                _append_rows(
                    inst,
                    metrics_df,
                    "GBM",
                    task_info,
                    run_info,
                    int(n_estimators),
                    int(max_depth),
                    float(learning_rate),
                )

    sweep_df = pd.DataFrame(sweep_rows).sort_values(
        [
            "benchmark",
            "model",
            "mnist_near_ood",
            "ood_type",
            "model_n_estimators",
            "model_max_depth",
            "model_learning_rate",
            "method",
        ]
    )
    raw_path = outdir / f"phase2_model_hparam_sweep_{timestamp}.csv"
    sweep_df.to_csv(raw_path, index=False)

    group_cols = [
        "benchmark",
        "model",
        "mnist_near_ood",
        "ood_type",
        "method",
        "model_n_estimators",
        "model_max_depth",
        "model_learning_rate",
        "rf_alpha_stop",
        "gbm_gamma",
        "gbm_check_every",
    ]
    summary = sweep_df.groupby(group_cols, dropna=False).agg(
        auroc_mean=("auroc", "mean"),
        auroc_std=("auroc", "std"),
        auroc_n=("auroc", "count"),
        fpr95_mean=("fpr95", "mean"),
        fpr95_std=("fpr95", "std"),
        fpr95_n=("fpr95", "count"),
        latency_mean=("latency_ms_per_instance", "mean"),
        latency_std=("latency_ms_per_instance", "std"),
        latency_n=("latency_ms_per_instance", "count"),
        mean_depth_id_mean=("mean_depth_id", "mean"),
        mean_depth_id_std=("mean_depth_id", "std"),
        mean_depth_id_n=("mean_depth_id", "count"),
        mean_depth_ood_mean=("mean_depth_ood", "mean"),
        mean_depth_ood_std=("mean_depth_ood", "std"),
        mean_depth_ood_n=("mean_depth_ood", "count"),
    ).reset_index()
    for metric in ("auroc", "fpr95", "latency", "mean_depth_id", "mean_depth_ood"):
        summary = _add_ci95(summary, f"{metric}_mean", f"{metric}_std", f"{metric}_n", f"{metric}_ci95")

    summary_path = outdir / f"phase2_model_hparam_sweep_across_runs_{timestamp}.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved model hyperparameter sweep to '{raw_path}'")
    print(f"Saved model hyperparameter sweep summary to '{summary_path}'")
    return raw_path, summary_path


# =============================================================================
# SECTION 4: Command-Line Interface
# =============================================================================
# Argument parsing and main entry point for running experiments from terminal.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run OOD Detection via Early-Stopping Dynamics in Tree Ensembles.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full experimental suite (all benchmarks, all Near-OOD variants, all analyses)
  python run_experiments.py --all --baseline-suite extended --runs 10

  # Single benchmark with specific configuration
  python run_experiments.py --benchmark covertype --tabular-near noise --runs 5

  # Hyperparameter sweep only
  python run_experiments.py --sweep --sweep-runs 3 --rf-alpha-stops 0.90 0.95 0.99
        """
    )
    parser.add_argument("--benchmark", choices=BENCHMARK_CHOICES, help="Run a single benchmark.")
    parser.add_argument("--mnist-near", choices=["emnist", "rotated", "all"], default="all", help="Near-OOD for MNIST.")
    parser.add_argument(
        "--tabular-near",
        choices=["permute", "noise", "missing", "subgroup", "all"],
        default="permute",
        help="Near-OOD construction for tabular datasets.",
    )
    parser.add_argument("--tabular-noise-scale", type=float, default=0.5, help="Noise scale (relative to feature std).")
    parser.add_argument("--tabular-missing-rate", type=float, default=0.1, help="Missingness rate for near-OOD.")
    parser.add_argument("--runs", type=int, default=30, help="Number of repeated runs.")
    parser.add_argument("--n-jobs", type=int, default=16, help="Parallelism for RF/IsolationForest.")
    parser.add_argument("--outdir", type=str, default=None, help="Output directory (default: outputs/phase2_<timestamp>).")
    parser.add_argument("--timestamp", type=str, default=None, help="Timestamp tag for output naming.")

    # Baseline suite controls
    parser.add_argument("--baseline-suite", choices=["core", "extended", "full"], default="extended", help="Baseline suite selection.")
    parser.add_argument("--baseline-subsample", type=int, default=10000, help="Subsample size for heavy baselines; <=0 disables.")
    parser.add_argument("--baseline-knn-k", type=int, default=10, help="k for kNN distance baseline.")
    parser.add_argument("--baseline-leafknn-k", type=int, default=5, help="k for Leaf-KNN baseline.")
    parser.add_argument("--baseline-lof-neighbors", type=int, default=35, help="Neighbors for LOF baseline.")
    parser.add_argument("--baseline-ocsvm-nu", type=float, default=0.05, help="nu for One-Class SVM baseline.")
    parser.add_argument("--baseline-gmm-components", type=int, default=10, help="Components for GMM baseline.")
    parser.add_argument("--baseline-pca-var", type=float, default=0.95, help="PCA explained variance (<=1.0) or component count (>1).")
    parser.add_argument("--baseline-include-mnist", action="store_true", help="Enable tabular baselines on MNIST.")

    # Single-command runner
    parser.add_argument("--all", action="store_true", help="Run metrics + diagnostics + sweep + operating points in one command.")

    # Main run options
    parser.add_argument("--save-instances", action="store_true", help="Save per-instance diagnostic CSVs (compressed).")
    parser.add_argument("--save-instances-runs", type=int, default=3, help="How many runs to save per-instance data for.")
    parser.add_argument(
        "--skip-main-run",
        action="store_true",
        help="Skip the main multi-run protocol and execute only the requested sweep(s).",
    )
    parser.add_argument("--rf-alpha-stop", type=float, default=0.95, help="LazyRF alpha_stop for the main run.")
    parser.add_argument("--gbm-gamma", type=float, default=3.0, help="LazyGBM gamma for the main run.")
    parser.add_argument("--gbm-check-every", type=int, default=1, help="Check LazyGBM stopping rule every k boosting stages.")
    parser.add_argument("--fusion-analysis", action="store_true", help="Run held-out fusion and dynamic ablation analysis.")
    parser.add_argument("--fusion-train-frac", type=float, default=0.5, help="Train fraction for held-out fusion models.")
    parser.add_argument("--fusion-max-iter", type=int, default=1000, help="Max iterations for logistic-regression fusion models.")

    # Diagnostics / analysis
    parser.add_argument("--analyze", action="store_true", help="Run diagnostics analysis on saved instance files.")

    # Operating-point / threshold stability analysis
    parser.add_argument("--operating-points", action="store_true", help="Compute operating-point metrics (threshold tuning/stability).")
    parser.add_argument("--op-calib-frac", type=float, default=0.5, help="Fraction of each split used for calibration (rest is eval).")
    parser.add_argument("--op-id-fprs", type=float, nargs="*", default=[0.001, 0.01, 0.05], help="Target ID false-alarm rates for ID-only thresholding.")
    parser.add_argument("--op-priors", type=float, nargs="*", default=[0.001, 0.01, 0.05, 0.1], help="OOD prevalence values for expected-rate calculations.")
    parser.add_argument("--op-no-youden-cross", action="store_true", help="Disable cross-OOD Youden thresholding (Far→Near and Near→Far).")

    # Sweep / tradeoffs
    parser.add_argument("--sweep", action="store_true", help="Run threshold sweep for trade-off curves.")
    parser.add_argument("--sweep-runs", type=int, default=1, help="Number of runs for the sweep (default: 1).")
    parser.add_argument("--rf-alpha-stops", type=float, nargs="*", default=[0.80, 0.90, 0.95, 0.98, 0.99], help="Alpha stops for RF sweep.")
    parser.add_argument("--gbm-gammas", type=float, nargs="*", default=[1.0, 2.0, 3.0, 4.0, 6.0], help="Gammas for GBM sweep.")
    parser.add_argument("--gbm-check-everys", type=int, nargs="*", default=[1, 5, 10], help="Stage-check intervals for GBM block-checking sweep.")

    # Model hyperparameter sensitivity
    parser.add_argument("--model-sweep", action="store_true", help="Run base-model hyperparameter sensitivity sweeps.")
    parser.add_argument("--model-sweep-runs", type=int, default=1, help="Number of runs for the model sweep (default: 1).")
    parser.add_argument("--rf-sweep-n-estimators", type=int, nargs="*", default=[100, 300], help="RF n_estimators grid.")
    parser.add_argument("--rf-sweep-max-depths", type=int, nargs="*", default=[0, 10, 20], help="RF max_depth grid; use 0 for None.")
    parser.add_argument("--gbm-sweep-n-estimators", type=int, nargs="*", default=[100, 300], help="GBM n_estimators grid.")
    parser.add_argument("--gbm-sweep-learning-rates", type=float, nargs="*", default=[0.05, 0.1, 0.2], help="GBM learning_rate grid.")
    parser.add_argument("--gbm-sweep-max-depths", type=int, nargs="*", default=[1, 3, 5], help="GBM weak-learner max_depth grid.")

    args = parser.parse_args()
    timestamp = args.timestamp or datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    outdir = _make_outdir(args.outdir, timestamp, bundle=True)

    lazy_params = LazyParams(
        rf_alpha_stop=args.rf_alpha_stop,
        gbm_gamma=args.gbm_gamma,
        gbm_check_every=args.gbm_check_every,
    )
    baseline_cfg = BaselineConfig(
        suite=args.baseline_suite,
        subsample=args.baseline_subsample,
        knn_k=args.baseline_knn_k,
        leafknn_k=args.baseline_leafknn_k,
        lof_neighbors=args.baseline_lof_neighbors,
        ocsvm_nu=args.baseline_ocsvm_nu,
        gmm_components=args.baseline_gmm_components,
        pca_variance=args.baseline_pca_var,
        include_mnist=args.baseline_include_mnist,
    )

    n_jobs = _resolve_n_jobs(args.n_jobs)

    do_save_instances = args.save_instances or args.all or args.analyze
    do_analyze = args.analyze or args.all
    do_sweep = args.sweep or args.all
    do_op = args.operating_points or args.all
    do_fusion = args.fusion_analysis or args.all
    do_model_sweep = args.model_sweep or args.all

    if args.skip_main_run and (args.all or do_analyze or do_op or do_fusion or do_save_instances):
        parser.error("--skip-main-run can only be used for standalone sweep/model-sweep commands.")

    op_cfg = None
    if do_op:
        op_cfg = OperatingPointConfig(
            calib_frac=float(args.op_calib_frac),
            id_fpr_targets=tuple(float(x) for x in args.op_id_fprs),
            priors=tuple(float(x) for x in args.op_priors),
            youden_cross=(not args.op_no_youden_cross),
        )

    fusion_cfg = None
    if do_fusion:
        fusion_cfg = FusionAblationConfig(
            train_frac=float(args.fusion_train_frac),
            max_iter=int(args.fusion_max_iter),
        )

    meta = None
    if not args.skip_main_run:
        meta = run_phase_2(
            benchmark_filter=args.benchmark,
            mnist_near=args.mnist_near,
            tabular_near=args.tabular_near,
            tabular_noise_scale=args.tabular_noise_scale,
            tabular_missing_rate=args.tabular_missing_rate,
            runs=args.runs,
            outdir=outdir,
            timestamp=timestamp,
            lazy_params=lazy_params,
            baseline_cfg=baseline_cfg,
            fusion_cfg=fusion_cfg,
            n_jobs=n_jobs,
            op_cfg=op_cfg,
            save_instances=do_save_instances,
            save_instances_runs=args.save_instances_runs,
        )

    if do_analyze:
        if not meta.get("saved_instance_files"):
            raise SystemExit("No saved instance files. Re-run with --save-instances or --all.")
        outputs = analyze_diagnostics(meta["saved_instance_files"], outdir, timestamp)
        _write_json(outdir / f"phase2_diagnostics_outputs_{timestamp}.json", outputs)
        print("Saved diagnostics:", outputs)

    if do_sweep:
        run_threshold_sweep(
            benchmark_filter=args.benchmark,
            mnist_near=args.mnist_near,
            tabular_near=args.tabular_near,
            tabular_noise_scale=args.tabular_noise_scale,
            tabular_missing_rate=args.tabular_missing_rate,
            outdir=outdir,
            timestamp=timestamp,
            rf_alpha_stops=list(args.rf_alpha_stops),
            gbm_gammas=list(args.gbm_gammas),
            gbm_check_everys=list(args.gbm_check_everys),
            gbm_gamma_for_check_sweep=float(args.gbm_gamma),
            baseline_cfg=baseline_cfg,
            n_jobs=n_jobs,
            runs=args.sweep_runs,
        )

    if do_model_sweep:
        run_model_hparam_sweep(
            benchmark_filter=args.benchmark,
            mnist_near=args.mnist_near,
            tabular_near=args.tabular_near,
            tabular_noise_scale=args.tabular_noise_scale,
            tabular_missing_rate=args.tabular_missing_rate,
            outdir=outdir,
            timestamp=timestamp,
            rf_n_estimators=[int(x) for x in args.rf_sweep_n_estimators],
            rf_max_depths=_normalize_optional_depths([int(x) for x in args.rf_sweep_max_depths]),
            gbm_n_estimators=[int(x) for x in args.gbm_sweep_n_estimators],
            gbm_learning_rates=[float(x) for x in args.gbm_sweep_learning_rates],
            gbm_max_depths=[int(x) for x in args.gbm_sweep_max_depths],
            lazy_params=lazy_params,
            baseline_cfg=baseline_cfg,
            n_jobs=n_jobs,
            runs=args.model_sweep_runs,
        )
