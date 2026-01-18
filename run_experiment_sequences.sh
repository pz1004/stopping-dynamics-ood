#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_ROOT="${OUT_ROOT:-outputs}"
LOG_DIR="${OUT_ROOT}/logs"
RUNS="${RUNS:-10}"
SWEEP_RUNS="${SWEEP_RUNS:-10}"

mkdir -p "$OUT_ROOT" "$LOG_DIR"

timestamp() {
  date +"%Y%m%dT%H%M%S"
}

unique_tag() {
  local label="$1"
  local base
  base="$(timestamp)_${label}"
  local tag="$base"
  local i=1
  while [[ -e "${OUT_ROOT}/phase2_${tag}" || -e "${LOG_DIR}/${tag}.log" ]]; do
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
  local outdir="${OUT_ROOT}/phase2_${tag}"
  local logfile="${LOG_DIR}/${tag}.log"
  mkdir -p "$outdir"
  echo "[RUN] ${label} -> ${outdir}" | tee -a "$logfile"
  "$PYTHON_BIN" run_experiments.py \
    --outdir "$outdir" \
    --timestamp "$tag" \
    "$@" 2>&1 | tee -a "$logfile"
}

# Full, exhaustive coverage (slow):
# - All benchmarks (MNIST/Covertype/HIGGS)
# - All Near-OOD variants (MNIST: emnist+rotated; tabular: permute+noise+missing+subgroup)
# - All baseline suites (core/extended/full)
# - All pipelines (metrics + diagnostics + sweep + operating points)
for suite in core extended full; do
  run_one "all_${suite}" \
    --all \
    --baseline-suite "$suite" \
    --baseline-include-mnist \
    --mnist-near all \
    --tabular-near all \
    --runs "$RUNS" \
    --sweep-runs "$SWEEP_RUNS"
done
