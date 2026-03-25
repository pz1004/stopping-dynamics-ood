#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_ROOT="${OUT_ROOT:-outputs/revision_plan}"
LOG_DIR="${OUT_ROOT}/logs"
N_JOBS="${N_JOBS:-1}"

# Main experiment counts.
MAIN_RUNS="${MAIN_RUNS:-30}"
MODEL_SWEEP_RUNS="${MODEL_SWEEP_RUNS:-10}"
BLOCK_SWEEP_RUNS="${BLOCK_SWEEP_RUNS:-10}"

# Explicit tabular perturbation strengths used throughout the revision runs.
TABULAR_NOISE_SCALE="${TABULAR_NOISE_SCALE:-0.5}"
TABULAR_MISSING_RATE="${TABULAR_MISSING_RATE:-0.1}"
PRELOAD_DATASETS="${PRELOAD_DATASETS:-0}"

# Restart / scoping controls.
START_STEP="${START_STEP:-1}"
STOP_STEP="${STOP_STEP:-5}"
STEP1_BENCHMARKS="${STEP1_BENCHMARKS:-mnist covertype higgs adult credit_default breast_cancer}"
STEP2_BENCHMARKS="${STEP2_BENCHMARKS:-mnist covertype higgs adult credit_default breast_cancer}"
STEP3_BENCHMARKS="${STEP3_BENCHMARKS:-mnist covertype higgs adult credit_default breast_cancer}"
STEP4_BENCHMARKS="${STEP4_BENCHMARKS:-}"

# Unified paper-bundle settings for diagnostics + paper assets.
PAPER_BUNDLE_RUNS="${PAPER_BUNDLE_RUNS:-$MAIN_RUNS}"
PAPER_BUNDLE_SWEEP_RUNS="${PAPER_BUNDLE_SWEEP_RUNS:-$BLOCK_SWEEP_RUNS}"
PAPER_ASSETS_FOCUS_BENCHMARK="${PAPER_ASSETS_FOCUS_BENCHMARK:-covertype}"
PAPER_ASSETS_FOCUS_MODEL="${PAPER_ASSETS_FOCUS_MODEL:-RF}"
PAPER_ASSETS_FOCUS_METHOD="${PAPER_ASSETS_FOCUS_METHOD:-DB_DepthNorm}"

# Sweep grids.
RF_SWEEP_N_ESTIMATORS="${RF_SWEEP_N_ESTIMATORS:-100 300}"
# `0` maps to sklearn `max_depth=None` via `_normalize_optional_depths`.
RF_SWEEP_MAX_DEPTHS="${RF_SWEEP_MAX_DEPTHS:-0 10 20}"
GBM_SWEEP_N_ESTIMATORS="${GBM_SWEEP_N_ESTIMATORS:-100 300}"
GBM_SWEEP_LEARNING_RATES="${GBM_SWEEP_LEARNING_RATES:-0.05 0.1 0.2}"
GBM_SWEEP_MAX_DEPTHS="${GBM_SWEEP_MAX_DEPTHS:-1 3 5}"
GBM_CHECK_EVERYS="${GBM_CHECK_EVERYS:-1 5 10}"
SWEEP_BASELINE_SUITE="${SWEEP_BASELINE_SUITE:-core}"

mkdir -p "$OUT_ROOT" "$LOG_DIR"

read_words() {
  local value="$1"
  local -n out_ref="$2"
  out_ref=()
  if [[ -z "${value//[[:space:]]/}" ]]; then
    return 0
  fi
  local tmp=()
  read -r -a tmp <<< "$value"
  local token
  for token in "${tmp[@]}"; do
    if [[ -n "$token" ]]; then
      out_ref+=("$token")
    fi
  done
}

require_nonempty() {
  local name="$1"
  shift
  if [[ "$#" -eq 0 ]]; then
    echo "[ERROR] ${name} resolved to an empty list." >&2
    exit 1
  fi
}

should_run_step() {
  local step="$1"
  [[ "$step" -ge "$START_STEP" && "$step" -le "$STOP_STEP" ]]
}

read_words "$RF_SWEEP_N_ESTIMATORS" rf_sweep_n_estimators
read_words "$RF_SWEEP_MAX_DEPTHS" rf_sweep_max_depths
read_words "$GBM_SWEEP_N_ESTIMATORS" gbm_sweep_n_estimators
read_words "$GBM_SWEEP_LEARNING_RATES" gbm_sweep_learning_rates
read_words "$GBM_SWEEP_MAX_DEPTHS" gbm_sweep_max_depths
read_words "$GBM_CHECK_EVERYS" gbm_check_everys
read_words "$STEP1_BENCHMARKS" step1_benchmarks
read_words "$STEP2_BENCHMARKS" step2_benchmarks
read_words "$STEP3_BENCHMARKS" step3_benchmarks
read_words "$STEP4_BENCHMARKS" step4_benchmarks

require_nonempty "RF_SWEEP_N_ESTIMATORS" "${rf_sweep_n_estimators[@]}"
require_nonempty "RF_SWEEP_MAX_DEPTHS" "${rf_sweep_max_depths[@]}"
require_nonempty "GBM_SWEEP_N_ESTIMATORS" "${gbm_sweep_n_estimators[@]}"
require_nonempty "GBM_SWEEP_LEARNING_RATES" "${gbm_sweep_learning_rates[@]}"
require_nonempty "GBM_SWEEP_MAX_DEPTHS" "${gbm_sweep_max_depths[@]}"
require_nonempty "GBM_CHECK_EVERYS" "${gbm_check_everys[@]}"
require_nonempty "STEP1_BENCHMARKS" "${step1_benchmarks[@]}"
require_nonempty "STEP2_BENCHMARKS" "${step2_benchmarks[@]}"
require_nonempty "STEP3_BENCHMARKS" "${step3_benchmarks[@]}"

timestamp() {
  date +"%Y%m%dT%H%M%S"
}

unique_tag() {
  local label="$1"
  local base
  base="$(timestamp)_${label}"
  local tag="$base"
  local i=1
  while [[ -e "${OUT_ROOT}/${tag}" || -e "${LOG_DIR}/${tag}.log" ]]; do
    tag="${base}_v${i}"
    i=$((i + 1))
  done
  printf "%s" "$tag"
}

run_one() {
  local label="$1"
  shift
  local tag
  tag="$(unique_tag "$label")"
  local outdir="${OUT_ROOT}/${tag}"
  local logfile="${LOG_DIR}/${tag}.log"
  mkdir -p "$outdir"
  echo "[RUN] ${label} -> ${outdir}" | tee -a "$logfile"
  set +e
  "$PYTHON_BIN" run_experiments.py \
    --outdir "$outdir" \
    --timestamp "$tag" \
    --n-jobs "$N_JOBS" \
    "$@" 2>&1 | tee -a "$logfile"
  local cmd_status=${PIPESTATUS[0]}
  set -e
  return "$cmd_status"
}

run_preload_step() {
  local tag
  tag="$(unique_tag "step0_download_datasets")"
  local outdir="${OUT_ROOT}/${tag}"
  local logfile="${LOG_DIR}/${tag}.log"
  mkdir -p "$outdir"
  echo "[RUN] step0_download_datasets -> ${outdir}" | tee -a "$logfile"
  set +e
  "$PYTHON_BIN" download_datasets.py 2>&1 | tee -a "$logfile"
  local cmd_status=${PIPESTATUS[0]}
  set -e
  return "$cmd_status"
}

run_paper_bundle_step() {
  local tag
  tag="$(unique_tag "step5_paper_bundle")"
  local outdir="${OUT_ROOT}/${tag}"
  local logfile="${LOG_DIR}/${tag}.log"
  mkdir -p "$outdir"

  echo "[RUN] step5_paper_bundle -> ${outdir}" | tee -a "$logfile"
  echo "[INFO] Building unified metrics + diagnostics + sweep bundle for paper assets." | tee -a "$logfile"

  set +e
  "$PYTHON_BIN" run_experiments.py \
    --outdir "$outdir" \
    --timestamp "$tag" \
    --n-jobs "$N_JOBS" \
    --mnist-near all \
    --tabular-near all \
    --tabular-noise-scale "$TABULAR_NOISE_SCALE" \
    --tabular-missing-rate "$TABULAR_MISSING_RATE" \
    --baseline-suite extended \
    --fusion-analysis \
    --save-instances \
    --save-instances-runs "$PAPER_BUNDLE_RUNS" \
    --analyze \
    --sweep \
    --sweep-runs "$PAPER_BUNDLE_SWEEP_RUNS" \
    --runs "$PAPER_BUNDLE_RUNS" 2>&1 | tee -a "$logfile"
  local cmd_status=${PIPESTATUS[0]}
  set -e
  if [[ "$cmd_status" -ne 0 ]]; then
    return "$cmd_status"
  fi

  echo "[RUN] build_paper_assets.py -> ${outdir}/paper_assets" | tee -a "$logfile"
  set +e
  "$PYTHON_BIN" build_paper_assets.py \
    --outdir "$outdir" \
    --focus-benchmark "$PAPER_ASSETS_FOCUS_BENCHMARK" \
    --focus-model "$PAPER_ASSETS_FOCUS_MODEL" \
    --focus-method "$PAPER_ASSETS_FOCUS_METHOD" 2>&1 | tee -a "$logfile"
  cmd_status=${PIPESTATUS[0]}
  set -e
  return "$cmd_status"
}

run_main_block() {
  local label="$1"
  local benchmark="$2"
  if [[ "$benchmark" == "mnist" ]]; then
    run_one "$label" \
      --benchmark "$benchmark" \
      --mnist-near all \
      --baseline-suite extended \
      --fusion-analysis \
      --runs "$MAIN_RUNS"
  else
    run_one "$label" \
      --benchmark "$benchmark" \
      --tabular-near all \
      --tabular-noise-scale "$TABULAR_NOISE_SCALE" \
      --tabular-missing-rate "$TABULAR_MISSING_RATE" \
      --baseline-suite extended \
      --fusion-analysis \
      --runs "$MAIN_RUNS"
  fi
}

run_model_sweep_block() {
  local label="$1"
  local benchmark="$2"
  if [[ "$benchmark" == "mnist" ]]; then
    run_one "$label" \
      --benchmark "$benchmark" \
      --mnist-near all \
      --skip-main-run \
      --baseline-suite "$SWEEP_BASELINE_SUITE" \
      --model-sweep \
      --model-sweep-runs "$MODEL_SWEEP_RUNS" \
      --rf-sweep-n-estimators "${rf_sweep_n_estimators[@]}" \
      --rf-sweep-max-depths "${rf_sweep_max_depths[@]}" \
      --gbm-sweep-n-estimators "${gbm_sweep_n_estimators[@]}" \
      --gbm-sweep-learning-rates "${gbm_sweep_learning_rates[@]}" \
      --gbm-sweep-max-depths "${gbm_sweep_max_depths[@]}"
  else
    run_one "$label" \
      --benchmark "$benchmark" \
      --tabular-near all \
      --tabular-noise-scale "$TABULAR_NOISE_SCALE" \
      --tabular-missing-rate "$TABULAR_MISSING_RATE" \
      --skip-main-run \
      --baseline-suite "$SWEEP_BASELINE_SUITE" \
      --model-sweep \
      --model-sweep-runs "$MODEL_SWEEP_RUNS" \
      --rf-sweep-n-estimators "${rf_sweep_n_estimators[@]}" \
      --rf-sweep-max-depths "${rf_sweep_max_depths[@]}" \
      --gbm-sweep-n-estimators "${gbm_sweep_n_estimators[@]}" \
      --gbm-sweep-learning-rates "${gbm_sweep_learning_rates[@]}" \
      --gbm-sweep-max-depths "${gbm_sweep_max_depths[@]}"
  fi
}

run_block_check_sweep() {
  local label="$1"
  local benchmark="$2"
  # Step 3 is intentionally GBM-focused for R2.5; RF is held at alpha=0.95.
  if [[ "$benchmark" == "mnist" ]]; then
    run_one "$label" \
      --benchmark "$benchmark" \
      --mnist-near all \
      --skip-main-run \
      --baseline-suite "$SWEEP_BASELINE_SUITE" \
      --sweep \
      --sweep-runs "$BLOCK_SWEEP_RUNS" \
      --rf-alpha-stops 0.95 \
      --gbm-gammas 3.0 \
      --gbm-check-everys "${gbm_check_everys[@]}"
  else
    run_one "$label" \
      --benchmark "$benchmark" \
      --tabular-near all \
      --tabular-noise-scale "$TABULAR_NOISE_SCALE" \
      --tabular-missing-rate "$TABULAR_MISSING_RATE" \
      --skip-main-run \
      --baseline-suite "$SWEEP_BASELINE_SUITE" \
      --sweep \
      --sweep-runs "$BLOCK_SWEEP_RUNS" \
      --rf-alpha-stops 0.95 \
      --gbm-gammas 3.0 \
      --gbm-check-everys "${gbm_check_everys[@]}"
  fi
}

if [[ "$PRELOAD_DATASETS" == "1" ]] || should_run_step 0; then
  echo "[STEP 0] Pre-download datasets before long experiment jobs"
  run_preload_step
fi

if should_run_step 1; then
  echo "[STEP 1] Fusion and dynamic-only ablations on all benchmarks"
  echo "         This is the highest-cost stage; use START_STEP/STOP_STEP and STEP1_BENCHMARKS to stage reruns."
  for benchmark in "${step1_benchmarks[@]}"; do
    run_main_block "step1_fusion_${benchmark}" "$benchmark"
  done
fi

if should_run_step 2; then
  echo "[STEP 2] Model hyperparameter sensitivity sweeps"
  for benchmark in "${step2_benchmarks[@]}"; do
    run_model_sweep_block "step2_model_sweep_${benchmark}" "$benchmark"
  done
fi

if should_run_step 3; then
  echo "[STEP 3] GBM-focused block-checking latency / performance sweeps"
  for benchmark in "${step3_benchmarks[@]}"; do
    run_block_check_sweep "step3_block_sweep_${benchmark}" "$benchmark"
  done
fi

if should_run_step 4; then
  if [[ "${#step4_benchmarks[@]}" -gt 0 ]]; then
    echo "[STEP 4] Optional targeted reruns"
    for benchmark in "${step4_benchmarks[@]}"; do
      run_main_block "step4_rerun_${benchmark}" "$benchmark"
    done
  else
    echo "[STEP 4] Optional targeted reruns skipped (STEP4_BENCHMARKS is empty)"
  fi
fi

if should_run_step 5; then
  echo "[STEP 5] Unified paper bundle (metrics, diagnostics, sweep, paper assets)"
  run_paper_bundle_step
fi
