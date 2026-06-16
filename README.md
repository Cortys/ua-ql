# Uncertainty-Aware Quantification Learning

Reproducible binary quantification benchmark on tabular data under prior-probability shift.

This repository contains the code needed to run the real-world benchmark, run the focused synthetic finite-sample and calibration-uncertainty experiments, and prepare the final paper tables and figures with `scripts/prepare_paper_artifacts.py`.

## What This Repo Provides

- Config-driven real-world benchmark pipeline with `Snakemake`
- QuaPy baseline methods plus custom quantifiers implemented in the local QuaPy submodule
- Deterministic APP sampling and seed-controlled runs
- Raw and aggregated metric artifacts for real-world experiments
- Focused synthetic finite-sample and calibration-uncertainty experiments and plots
- Paper artifact preparation into `paper/tables/` and `paper/gfx/`
- Environment and run metadata for reproducibility

## Repository Layout

- `src/uaql`: experiment framework for datasets, preprocessing, methods, protocol, metrics, and results
- `libs/quapy`: local QuaPy fork/submodule where custom quantifiers live
- `config/*.yaml`: real-world benchmark configuration
- `scripts/run_experiment.py`: run one real-world benchmark job
- `scripts/aggregate_results.py`: aggregate real-world raw outputs
- `scripts/synthetic_finite_sample_focus.py`: run the focused synthetic finite-sample experiment
- `scripts/synthetic_calibration_uncertainty_focus.py`: run the focused synthetic calibration-uncertainty experiment
- `scripts/prepare_paper_artifacts.py`: prepare final paper-ready tables and figures
- `Snakefile`: real-world benchmark workflow orchestration
- `results/`: default output directory for benchmark and synthetic artifacts
- `paper/`: default output directory for final paper tables and copied figures

## From Zero To Paper Artifacts

Run all commands from the repository root.

### 1. Set Up The Environment

Clone with submodules, or initialize the QuaPy submodule after cloning:

```bash
git submodule update --init --recursive
```

Install the Python environment with development tools:

```bash
uv sync --group dev
```

The project requires Python `>=3.13`. The environment uses the editable local QuaPy submodule declared in `pyproject.toml`.

### 2. Check The Configuration

The real-world benchmark is controlled by `config/defaults.yaml`, `config/experiment.yaml`, `config/small_sample_experiment.yaml`, `config/datasets.yaml`, and `config/methods.yaml`. The default profile writes to `results/`; the small-sample profile writes to `results/small_sample/`.

To inspect the configured Snakemake jobs without running them:

```bash
uv run snakemake -n
```

### 3. Run The Real-World Benchmark

Run the configured real-world workflow:

```bash
uv run snakemake -j 4
```

Adjust `-j 4` to match the available CPU and memory budget. This runs both the default sample-size-100 profile and the sample-size-25 profile, then writes raw results, aggregated tables, ACC/PACC comparison plots, and environment reports under `results/`.

The comparison plots are written to `results/plots/{acc,pacc}/` for the default profile and `results/small_sample/plots/{acc,pacc}/` for the sample-size-25 profile.

If raw results already exist and only aggregation needs to be regenerated, run `scripts/aggregate_results.py` for the relevant experiment file and result directory.

### 4. Run The Focused Synthetic Experiments

There are two focused synthetic streams:

- `scripts/synthetic_finite_sample_focus.py` isolates finite target-sample effects with calibration size fixed at `1000`.
- `scripts/synthetic_calibration_uncertainty_focus.py` sweeps calibration sample sizes and uses `--pushdown-beta-prior 1.0` by default to match Bayesian CC's uniform calibration prior.

Run the finite-sample focus stream:

```bash
uv run python scripts/synthetic_finite_sample_focus.py \
  --out-dir results/synthetic_finite_sample_focus \
  --n-jobs 4
```

Run the calibration-uncertainty focus stream:

```bash
uv run python scripts/synthetic_calibration_uncertainty_focus.py \
  --out-dir results/synthetic_calibration_uncertainty_focus \
  --n-jobs 4
```

Both scripts write raw data, summaries, and plots under their `--out-dir`. Use `--quick` for a smoke run and `--plot-only` to regenerate summaries and plots from an existing raw parquet file.

The calibration-uncertainty stream uses sample sizes `25` and `250`, sweeps calibration size, and generates heatmaps with TPR/FPR on the y-axis and calibration size on the x-axis.

### 5. Prepare Final Paper Tables And Figures

After running the real-world benchmark and the finite-sample synthetic stream, run:

```bash
uv run python scripts/prepare_paper_artifacts.py \
  --results-dir results \
  --tables-out-dir paper/tables \
  --figures-out-dir paper/gfx
```

This writes paper-ready default and small-sample real-world tables to `paper/tables/` and copies the selected paper figures to `paper/gfx/`, including finite-sample MAE, CI-size, and coverage-gap heatmaps. Calibration-uncertainty figures are currently generated for inspection under `results/synthetic_calibration_uncertainty_focus/plots/`; they are not copied by `prepare_paper_artifacts.py` yet.

## Useful Development Commands

Run one real-world job manually:

```bash
uv run python scripts/run_experiment.py \
  --config-dir config \
  --experiment-file experiment.yaml \
  --dataset ionosphere \
  --method mean_finite_sample_pushdown_acc \
  --split-seed 0 \
  --app-seed 0
```

Generate ACC and PACC comparison plots from existing raw real-world results where possible:

```bash
uv run python scripts/comparison_plots.py \
  --config-dir config \
  --experiment-file experiment.yaml \
  --out-dir results/plots \
  --lazy
```

For the small-sample profile, use `--experiment-file small_sample_experiment.yaml`; the default output directory then resolves to `results/small_sample/plots`.

Generate the UP-ACC beta illustration plot:

```bash
uv run python scripts/generate_betas_plot.py 5 3 10 30 8 5 betas.svg --fisher-epsilon 0
```

Inspect one configured dataset:

```bash
uv run python scripts/inspect_dataset.py --config-dir config --experiment-file experiment.yaml --dataset ionosphere
```

## Reproducibility Notes

For each real-world run, the pipeline stores raw metric rows plus metadata next to the raw parquet file. The environment snapshot in `results/reports/environment.json` records:

- git hashes and dirty flags for this repository and the QuaPy submodule
- Python and platform information
- package versions
- `uv.lock` hash
- config file hashes and snapshots

The real-world workflow is seed-controlled by `config/defaults.yaml` plus the selected experiment override file. The configured APP seed list uses a single seed, while APP repeats provide repeated samples per prevalence.
