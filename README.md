# Finite-sample quantification

Estimate class proportions in a particular sample from hard classifier predictions and a labeled calibration set. The experiments compare these estimates with population quantifiers on synthetic and UCI data.

## Setup

Use Python 3.13, uv and Linux with g++ for exact multiclass convolution. The pinned [QuaPy fork](https://github.com/Cortys/QuaPy) contains the binary quantifiers. Cloning the submodule requires read access to that fork.

```sh
git submodule update --init --recursive
uv sync --locked --group dev
uv run pytest -q
```

## Project map

| Path | Purpose |
| --- | --- |
| `src/uaql/` | Data loading, classifier training, sampling protocols and metrics |
| `libs/quapy/quapy/method/confidence.py` | Binary Bayesian and finite-sample quantifiers |
| `config/`, `Snakefile`, `scripts/` | Binary experiments, aggregation and plots |
| `journal/exact.py` | Enumeration of compatible tables |
| `journal/multiclass/extension/` | Exact convolution in Python and C++, and the benchmark for four or more classes |
| `journal/importance_study/study.py` | Uniform and informed importance sampling, posterior summaries and scoring |
| `journal/importance_study/pooled/`, `journal/crossover/` | Synthetic experiments on sample size and class count |
| `tests/`, `journal/**/test_*.py` | Protocol, estimator and numerical checks |

## Experiments

Run from the repository root. Binary outputs go to `results/`. Multiclass scripts write beside the study modules or under `journal/output/`. The UCI runs download data on first use. Full validation and sampling runs can require substantial time and memory.

```sh
# Binary benchmark and synthetic evaluation
uv run snakemake -j 4
uv run python scripts/synthetic_finite_sample_focus.py --out-dir results/synthetic_finite_sample_focus --n-jobs 4
uv run python journal_binary_audit/audit.py

# Multiclass studies
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run python -m journal.importance_study.scale_validation
uv run python -m journal.importance_study.validation_table
uv run python -m journal.importance_study.pooled.run
uv run python -m journal.importance_study.pooled.refine 64000 256000 1024000 4096000 16384000 65536000
uv run python -m journal.importance_study.pooled.heatmap
uv run python -m journal.crossover.study
uv run python -m journal.crossover.study extra
uv run python -m journal.crossover.report

# UCI benchmark for three classes, then four or more
uv run python -m journal.run
uv run python -m journal.report
uv run python -m journal.multiclass.extension.benchmark
```

## License

The code in this repository is available under the [MIT License](LICENSE). The QuaPy submodule retains its own license.
