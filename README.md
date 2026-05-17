# Uncertainty-Aware Quantification Learning

Reproducible binary quantification benchmark on tabular data under prior-probability shift.

## What This Repo Provides
- Config-driven benchmark pipeline with `Snakemake`
- QuaPy baseline methods plus custom methods implemented in the local QuaPy submodule
- Deterministic APP sampling and seed-controlled runs
- Raw and aggregated metric artifacts
- Environment and run metadata for reproducibility

## Repository Layout
- `src/uaql`: experiment framework (datasets, preprocessing, methods, protocol, metrics, results)
- `libs/quapy`: local QuaPy fork/submodule where custom quantifiers live
- `config/*.yaml`: benchmark configuration
- `scripts/*`: thin CLIs for run/aggregate/inspect/export
- `Snakefile`: workflow orchestration
- `results/`: benchmark artifacts

## Quickstart
1. Install dependencies:
```bash
uv sync --group dev
```
2. Run full configured benchmark:
```bash
uv run snakemake -j 4
```
3. Run one job manually:
```bash
uv run python scripts/run_experiment.py \
  --config-dir config \
  --dataset ionosphere \
  --method pushdown_acc \
  --split-seed 0 \
  --app-seed 0
```
4. Aggregate existing raw outputs:
```bash
uv run python scripts/aggregate_results.py --results-dir results --out-dir results/aggregated
```
5. Export environment metadata snapshot:
```bash
uv run python scripts/export_environment.py --output results/reports/environment.json
```

## Configuration
- `config/defaults.yaml`: default model/split/protocol/seeds/output
- `config/experiment.yaml`: overrides applied on top of defaults
- `config/methods.yaml`: method configs and enabled methods
- `config/datasets.yaml`: dataset registry and active dataset subset

`config/datasets.yaml` uses:
- `datasets`: full registry
- `enabled`: active subset used by Snakemake expansion

## Reproducibility Artifacts
For each run, the pipeline stores:
- Raw rows: `results/raw/{dataset}/{method}/split_{split_seed}_app_{app_seed}.parquet`
- Per-job metadata JSON next to each raw parquet
- Aggregated tables in `results/aggregated/`
- Environment snapshot in `results/reports/environment.json` including:
  - git hashes and dirty flags (repo + QuaPy submodule)
  - Python/platform info
  - package versions
  - `uv.lock` hash
  - config file hashes and snapshots

## Plots

To generate the UP-ACC illustration plot:
```bash
uv run python scripts/generate_betas_plot.py 5 3 10 30 8 5 betas.svg --fisher-epsilon 0
```
