# Uncertainty-Aware Quantification Learning

Reproducible binary quantification benchmark on tabular data under prior-probability shift.

This repository contains the code needed to run the real-world benchmark, run the focused synthetic finite-sample experiment, and prepare the final paper tables and figures with `scripts/prepare_paper_artifacts.py`.

## What This Repo Provides

- Config-driven real-world benchmark pipeline with `Snakemake`
- QuaPy baseline methods plus custom quantifiers implemented in the local QuaPy submodule
- Deterministic APP sampling and seed-controlled runs
- Raw and aggregated metric artifacts for real-world experiments
- Focused synthetic finite-sample experiment and plots
- Paper artifact preparation into `paper/tables/` and `paper/gfx/`
- Environment and run metadata for reproducibility

## Repository Layout

- `src/uaql`: experiment framework for datasets, preprocessing, methods, protocol, metrics, and results
- `libs/quapy`: local QuaPy fork/submodule where custom quantifiers live
- `config/*.yaml`: real-world benchmark configuration
- `scripts/run_experiment.py`: run one real-world benchmark job
- `scripts/aggregate_results.py`: aggregate real-world raw outputs
- `scripts/synthetic_finite_sample_focus.py`: run the focused synthetic finite-sample experiment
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

Install the locked Python environment with development tools:

```bash
uv sync --group dev
```

The project requires Python `>=3.13`. The environment uses the editable local QuaPy submodule declared in `pyproject.toml`.

### 2. Check The Real-World Configuration

The real-world benchmark is controlled by:

- `config/defaults.yaml`: model, split, APP protocol, seeds, output defaults
- `config/experiment.yaml`: experiment overrides, including `output.base_dir`
- `config/datasets.yaml`: enabled real-world datasets
- `config/methods.yaml`: enabled quantification methods

The default paper-relevant real-world setup writes to `results/` and uses the enabled datasets and methods in those files. To inspect the concrete Snakemake targets without running them:

```bash
uv run snakemake -n
```

### 3. Run The Real-World Benchmark

Run the full configured real-world workflow:

```bash
uv run snakemake -j 4
```

Increase or decrease `-j 4` to match the available CPU and memory budget. The workflow creates:

- `results/raw/{dataset}/{method}/split_{split_seed}_app_{app_seed}.parquet`
- per-job metadata JSON files next to the raw parquet files
- `results/aggregated/per_dataset.parquet` and `results/aggregated/per_dataset.csv`
- `results/aggregated/per_method.parquet` and `results/aggregated/per_method.csv`
- `results/aggregated/per_prevalence.parquet` and `results/aggregated/per_prevalence.csv`
- `results/aggregated/global.parquet` and `results/aggregated/global.csv`
- `results/aggregated/per_dataset_mae_table.csv`
- `results/aggregated/per_dataset_mrae_table.csv`
- `results/aggregated/per_dataset_kld_table.csv`
- `results/reports/environment.json`

The paper artifact preparation script specifically requires `results/aggregated/per_dataset.csv` from this step.

If the raw real-world results already exist and only aggregation needs to be regenerated, run:

```bash
uv run python scripts/aggregate_results.py \
  --config-dir config \
  --results-dir results \
  --out-dir results/aggregated
```

If the environment snapshot needs to be regenerated separately, run:

```bash
uv run python scripts/export_environment.py \
  --config-dir config \
  --output results/reports/environment.json
```

### 4. Run The Focused Synthetic Experiment

Run the synthetic finite-sample focus experiment with the default paper grid:

```bash
uv run python scripts/synthetic_finite_sample_focus.py \
  --out-dir results/synthetic_finite_sample_focus \
  --n-jobs 4
```

Increase or decrease `--n-jobs 4` to match the available CPU and memory budget. The default synthetic setup uses:

- scenarios: `fixed_finite_target`, `random_finite_target`, `random_population_target`
- sample sizes: `10 25 50 100 250 500 1000`
- prevalences: `0.00 0.04 0.08 0.20 0.50 0.80 0.92 0.96 1.00`
- TPR/FPR pairs: `(1.00, 0.00)`, `(0.98, 0.02)`, `(0.95, 0.05)`, `(0.92, 0.08)`, `(0.90, 0.10)`, `(0.80, 0.20)`, `(0.70, 0.30)`
- repeats: `30`
- calibration size: `1000`
- posterior samples: `1024`
- confidence level: `0.95`

This creates:

- `results/synthetic_finite_sample_focus/raw/finite_sample_focus_results.parquet`
- `results/synthetic_finite_sample_focus/summary/finite_sample_focus_summary.parquet`
- plots under `results/synthetic_finite_sample_focus/plots/`

The paper artifact preparation script specifically copies these synthetic figures:

- `results/synthetic_finite_sample_focus/plots/difference_heatmaps/heatmap_diff_MAE__random_finite_target.pdf`
- `results/synthetic_finite_sample_focus/plots/difference_heatmaps/heatmap_diff_MAE__random_population_target.pdf`

To smoke-test the synthetic pipeline before the full run, use:

```bash
uv run python scripts/synthetic_finite_sample_focus.py \
  --out-dir results/synthetic_finite_sample_focus_quick \
  --quick \
  --n-jobs 2
```

To regenerate synthetic summaries and plots from an existing full raw result file without rerunning the simulation, use:

```bash
uv run python scripts/synthetic_finite_sample_focus.py \
  --out-dir results/synthetic_finite_sample_focus \
  --plot-only
```

### 5. Verify Required Inputs

Before preparing final paper artifacts, these files must exist:

```text
results/aggregated/per_dataset.csv
results/synthetic_finite_sample_focus/plots/difference_heatmaps/heatmap_diff_MAE__random_finite_target.pdf
results/synthetic_finite_sample_focus/plots/difference_heatmaps/heatmap_diff_MAE__random_population_target.pdf
```

### 6. Prepare Final Paper Tables And Figures

Run:

```bash
uv run python scripts/prepare_paper_artifacts.py \
  --results-dir results \
  --tables-out-dir paper/tables \
  --figures-out-dir paper/gfx
```

This writes paper-ready LaTeX table snippets and companion CSVs to `paper/tables/`:

- `paper/tables/real_average_ranks.tex`
- `paper/tables/real_per_dataset_metrics.tex`
- `paper/tables/real_uncertainty.tex`
- `paper/tables/real_average_ranks.csv`
- `paper/tables/real_restricted_per_dataset.csv`

It also copies paper-ready synthetic figure PDFs to `paper/gfx/`:

- `paper/gfx/synthetic_mae_random_finite_target.pdf`
- `paper/gfx/synthetic_mae_random_population_target.pdf`

## Useful Development Commands

Run one real-world job manually:

```bash
uv run python scripts/run_experiment.py \
  --config-dir config \
  --dataset ionosphere \
  --method mean_finite_sample_pushdown_acc \
  --split-seed 0 \
  --app-seed 0
```

Generate ACC and PACC comparison plots from existing raw real-world results where possible:

```bash
uv run python scripts/comparison_plots.py \
  --config-dir config \
  --out-dir results/plots \
  --lazy
```

Generate the UP-ACC beta illustration plot:

```bash
uv run python scripts/generate_betas_plot.py 5 3 10 30 8 5 betas.svg --fisher-epsilon 0
```

Inspect one configured dataset:

```bash
uv run python scripts/inspect_dataset.py --config-dir config --dataset ionosphere
```

## Reproducibility Notes

For each real-world run, the pipeline stores raw metric rows plus metadata next to the raw parquet file. The environment snapshot in `results/reports/environment.json` records:

- git hashes and dirty flags for this repository and the QuaPy submodule
- Python and platform information
- package versions
- `uv.lock` hash
- config file hashes and snapshots

The real-world workflow is seed-controlled by `config/defaults.yaml`. QuaPy LeQua datasets use one APP seed per dataset in the Snakemake expansion, while the UCI datasets use the configured APP seed list.
