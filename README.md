# Finite-sample quantification

Estimate class proportions in a particular sample from hard classifier predictions and a labeled calibration set. The experiments compare these estimates with population quantifiers on synthetic and UCI data.

## Setup

Use Python 3.13, uv and Linux with g++ for exact multiclass convolution. The pinned [QuaPy fork](https://github.com/Cortys/QuaPy) contains the binary and multiclass quantifiers. Cloning the submodule requires read access to that fork.

```sh
git submodule update --init --recursive
uv sync --locked --group dev
uv run pytest -q
```

## Project map

| Path | Purpose |
| --- | --- |
| `libs/quapy/quapy/method/confidence.py` | Binary quantifiers and `MulticlassFiniteSamplePushdownACC` |
| `libs/quapy/quapy/method/multiclass/` | Enumeration, direct convolution, quadrature and importance sampling |
| `src/uaql/` | Experiment setup, data preparation, protocols and metrics |
| `src/uaql/multiclass/` | UCI and synthetic study designs, seeds and inference budgets |
| `config/`, `Snakefile`, `scripts/` | Binary experiments, aggregation and plots |
| `scripts/journal/` | Multiclass runners, reports and binary audit |
| `tests/` | Protocol, estimator and numerical checks |

## Experiments

Run from the repository root. Outputs go to `results/`, with journal studies under `results/journal/`. UCI runners fetch datasets before starting workers. Full validation and sampling runs can require substantial time and memory.

```sh
# Binary benchmark and synthetic evaluation
uv run snakemake -j 4
uv run python scripts/synthetic_finite_sample_focus.py --out-dir results/synthetic_finite_sample_focus --n-jobs 4
uv run python scripts/journal/binary_audit.py

# Multiclass studies
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run python scripts/journal/scale_validation.py
uv run python scripts/journal/validation_table.py
uv run python scripts/journal/pooled.py
uv run python scripts/journal/refine.py 64000 256000 1024000 4096000 16384000 65536000
uv run python scripts/journal/heatmap.py
uv run python scripts/journal/crossover.py
uv run python scripts/journal/crossover.py extra
uv run python scripts/journal/crossover_report.py

# UCI benchmark for three classes, then four or more
uv run python scripts/journal/three_class.py
uv run python scripts/journal/three_class_report.py
uv run python scripts/journal/benchmark.py
```

## License

The code in this repository is available under the [MIT License](LICENSE). The QuaPy submodule retains its own license.
