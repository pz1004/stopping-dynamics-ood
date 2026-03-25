# Early-Stopping Dynamics for OOD Detection in Tree Ensembles

This repo runs the Phase 2 experiments from `main.tex`, evaluating out-of-distribution
signals derived from lazy (early-stop) inference in Random Forests and Gradient Boosted
Trees.

See `EXPERIMENTS.md` for dataset shifts and experimental settings.

## Quickstart
Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run a small MNIST experiment (fast sanity check):

```bash
python3 run_experiments.py \
  --benchmark mnist \
  --mnist-near emnist \
  --runs 1 \
  --baseline-suite core
```

Outputs land in `outputs/phase2_<timestamp>/` by default.

## Reproducing experiments
Single benchmark with diagnostics, sweeps, and operating points:

```bash
python3 run_experiments.py \
  --benchmark mnist \
  --mnist-near emnist \
  --runs 30 \
  --baseline-suite extended \
  --save-instances \
  --analyze \
  --operating-points \
  --sweep \
  --sweep-runs 10 \
  --n-jobs 1
```

Full sweep across all benchmarks, Near-OOD variants, and baseline suites:

```bash
RUNS=30 SWEEP_RUNS=10 bash run_experiment_sequences.sh
```

Note: `run_experiment_sequences.sh` does not pass `--n-jobs`. If you need single-thread
settings (as in `main.tex`), run the commands manually or edit the script to add
`--n-jobs 1`.

## Outputs
Key files written under `outputs/phase2_<timestamp>/`:

- `phase2_ood_metrics_summary_<timestamp>.csv`: per-run AUROC and FPR@95.
- `phase2_ood_metrics_across_runs_<timestamp>.csv`: mean +/- 95% CI across runs.
- `phase2_run_metadata_<timestamp>.json`: run configuration and bookkeeping.
- `phase2_diagnostics_*`: feature separation, depth summaries, and transfer probe.
- `phase2_tradeoff_sweep_<timestamp>.csv`: alpha_stop / gamma sweeps.
- `instances/phase2_instances_*.csv.gz`: per-instance trajectories (when saved).

To build paper tables and figures from a run directory:

```bash
python3 build_paper_assets.py --outdir outputs/phase2_<timestamp>
```

## Hardware and time
Reported environment in `main.tex`:

- CPU: Intel Core i9-10980XE
- RAM: 128 GB
- Software: Python 3.12, NumPy 2.4.1, SciPy 1.17.0, scikit-learn 1.8.0
- Execution: single-threaded

Runtime scales with `--runs`, baseline suite, and whether you enable deep ensembles
or tabular baselines on MNIST. Use `--baseline-suite core` and `--runs 1` for quick
checks, and `--n-jobs` to control parallelism.

## Notes
- Datasets are downloaded on first use. Most remote datasets come from OpenML
  (MNIST, Fashion-MNIST, Covertype, HIGGS, Adult, Credit Default), while
  EMNIST Letters now falls back to `torchvision.datasets.EMNIST` if the OpenML
  alias is unavailable.
- HIGGS falls back to synthetic data if OpenML download fails.
