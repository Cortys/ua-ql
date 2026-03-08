# Reproducible Binary Quantification Benchmark

## Objective

Implement a reproducible experimental benchmark for binary quantification on tabular data under **prior-probability shift** using the **Artificial Prevalence Protocol (APP)**.

The benchmark should compare:

### Existing methods via QuaPy

* CC
* ACC
* PCC
* PACC
* BayesianCC
* MM

### New methods to implement in the local QuaPy fork

* Pushdown-ACC
* Pushdown-ACC with discretized inference
* BayesianCC with discretized inference

The project already exists, uses **uv**, and includes a local QuaPy fork as a git submodule at:

```text
libs/quapy
```

The main package lives in:

```text
src/uaql
```

The entire benchmark should be runnable reproducibly via **Snakemake**.

---

# 1. Core implementation requirements

## 1.1 Experimental setting

* Binary quantification only
* Tabular datasets only
* Evaluation under **prior-probability shift**
* Test sampling via **Artificial Prevalence Protocol (APP)**

## 1.2 Base classifier

Use **logistic regression** as the base classifier.

Even though the original wording said “linear regression,” the intended model here is clearly a linear probabilistic classifier for binary classification.

Use:

```python
sklearn.linear_model.LogisticRegression
```

with probability estimates via `predict_proba`.

Default settings:

* `solver="liblinear"` or another robust default
* `max_iter=1000`
* configurable random seed

## 1.3 Reproducibility

All randomness must be explicit and seed-controlled:

* data split seed
* APP sampling seed
* classifier seed
* any posterior sampling seed
* any discretization randomness, if present

All outputs must save enough metadata to reproduce a run exactly.

---

# 2. Project structure

Use this structure, adapted to the existing package path:

```text
project/
├─ Snakefile
├─ config/
│  ├─ datasets.yaml
│  ├─ methods.yaml
│  ├─ experiment.yaml
│  └─ defaults.yaml
├─ libs/
│  └─ quapy/
├─ scripts/
│  ├─ run_experiment.py
│  ├─ aggregate_results.py
│  ├─ inspect_dataset.py
│  └─ export_environment.py
├─ src/
│  └─ uaql/
│     ├─ __init__.py
│     ├─ config.py
│     ├─ datasets.py
│     ├─ preprocessing.py
│     ├─ methods.py
│     ├─ protocol.py
│     ├─ evaluation.py
│     ├─ results.py
│     ├─ utils.py
│     └─ logging.py
├─ tests/
│  ├─ test_datasets.py
│  ├─ test_protocol.py
│  ├─ test_metrics.py
│  └─ test_experiment_smoke.py
├─ results/
│  ├─ raw/
│  ├─ aggregated/
│  └─ reports/
└─ .snakemake/
```

---

# 3. Separation of responsibilities

## 3.1 `src/uaql/datasets.py`

Responsible for:

* dataset registry
* dataset loading
* binary target normalization
* deterministic train/validation/test split
* returning split metadata

Suggested interface:

```python
def load_dataset(name: str, split_seed: int, config: dict) -> DatasetBundle:
    ...
```

`DatasetBundle` should contain:

* `X_train`, `y_train`
* `X_val`, `y_val`
* `X_test_pool`, `y_test_pool`
* dataset metadata
* feature metadata if available

## 3.2 `src/uaql/preprocessing.py`

Responsible for:

* tabular preprocessing
* classifier pipeline construction

Use a deterministic sklearn pipeline:

* imputation if needed
* one-hot encoding for categorical features
* scaling for numeric features
* logistic regression classifier

Suggested interface:

```python
def make_classifier(config: dict, random_state: int):
    ...
```

## 3.3 `src/uaql/methods.py`

Responsible for:

* method registry
* instantiation of built-in QuaPy methods
* instantiation of new local QuaPy methods
* exposing one uniform interface to the experiment runner

Suggested interface:

```python
def make_quantifier(method_name: str, classifier, config: dict):
    ...
```

Supported method keys:

* `cc`
* `acc`
* `pcc`
* `pacc`
* `bayesian_cc`
* `mm`
* `pushdown_acc`
* `pushdown_acc_discrete`
* `bayesian_cc_discrete`

## 3.4 `src/uaql/protocol.py`

Responsible for:

* APP prevalence grid construction
* deterministic APP sample generation

Suggested interface:

```python
def generate_app_samples(
    X_pool,
    y_pool,
    sample_size: int,
    prevalences: list[float],
    repeats_per_prevalence: int,
    random_state: int,
):
    ...
```

Each returned sample should include:

* `sample_id`
* `target_prevalence`
* `X_sample`
* `y_sample`

## 3.5 `src/uaql/evaluation.py`

Responsible for:

* metrics
* evaluation row construction
* grouped aggregation helpers

Required metrics:

* AE
* SE
* Bias

Suggested functions:

```python
def ae(true_q: float, pred_q: float) -> float: ...
def se(true_q: float, pred_q: float) -> float: ...
def bias(true_q: float, pred_q: float) -> float: ...
```

## 3.6 `src/uaql/results.py`

Responsible for:

* writing raw outputs
* writing aggregate outputs
* writing metadata JSON/YAML
* consistent schema enforcement

## 3.7 `scripts/run_experiment.py`

Responsible for:

* parsing config
* loading one dataset split
* fitting one method
* running APP
* saving one raw results file

## 3.8 `scripts/aggregate_results.py`

Responsible for:

* collecting raw outputs
* computing summary tables
* writing aggregate CSV/parquet outputs

## 3.9 `scripts/export_environment.py`

Responsible for:

* saving package versions
* saving git commit hashes
* saving Python version
* saving environment metadata for reproducibility

---

# 4. QuaPy integration requirements

## 4.1 Strong constraint

Do not reimplement standard quantifiers outside QuaPy unless absolutely necessary.

Use QuaPy-native implementations for:

* CC
* ACC
* PCC
* PACC
* BayesianCC
* MM

## 4.2 New methods must be implemented inside the QuaPy fork

Implement the following directly inside:

```text
libs/quapy
```

Suggested class names:

* `PushdownACC`
* `PushdownACCDiscrete`
* `BayesianCCDiscrete`

Add them in a way that is idiomatic for QuaPy and easy to upstream later.

## 4.3 Backward compatibility

Do not break existing QuaPy APIs.
Use minimal, well-contained modifications.

## 4.4 QuaPy deliverables

Inside `libs/quapy`, Codex should:

* add new quantifier classes
* add tests for them if QuaPy has a local test suite
* add docstrings
* expose them through any method registry/factory if QuaPy uses one

---

# 5. Standard methods to benchmark

Use QuaPy’s built-in versions of:

* CC
* ACC
* PCC
* PACC
* BayesianCC
* MM

Codex should inspect the local submodule and use the existing names/classes there.
If the exact class names differ, keep the differences hidden inside `src/uaql/methods.py`.

---

# 6. New method specification

# 6.1 Pushdown-ACC

## Goal

Implement an uncertainty-aware ACC-style quantifier based on posterior uncertainty over confusion-matrix-derived quantities.

For binary quantification, define:

* (P^+ = P(\hat{Y}=1 \mid Y=1))
* (P^- = P(\hat{Y}=1 \mid Y=0))

These should be modeled as Beta-distributed posterior random variables estimated from validation confusion counts.

Given observed test predicted-positive prevalence (\hat{q}_{\hat{Y}}), define:

[
Q_Y = \frac{\hat{q}_{\hat{Y}} - P^-}{P^+ - P^-}
]

This induces a posterior over (Q_Y), the positive-class prevalence.

## Posterior parameters

Using validation counts and a configurable Beta prior:

[
P^+ \sim \mathrm{Beta}(tp + a_0,\ fn + b_0)
]

[
P^- \sim \mathrm{Beta}(fp + a_0,\ tn + b_0)
]

Default prior:

* `a0 = 1`
* `b0 = 1`

## Required numerical safeguards

Handle:

* denominator near zero
* invalid prevalence values outside `[0,1]`
* degenerate confusion counts
* all-positive/all-negative predictions

Configurable handling strategies:

* `clip`
* `truncate`
* `reject_small_denominator`
* `regularize_denominator`

Recommended defaults:

* sampled/point summaries: `clip`
* discretized inference: `truncate`

---

# 6.2 Pushdown-ACC discrete

## Goal

Implement a discretized posterior approximation for the Pushdown-ACC transform.

## Required approach

Construct a discretized posterior over (Q_Y) by discretizing the support of (P^+) and (P^-).

### Algorithm

For one test sample:

1. Compute thresholded predicted-positive prevalence:
   [
   \hat{q}_{\hat{Y}} = \frac{1}{n} \sum_i \mathbf{1}[\hat{y}_i=1]
   ]

2. Construct grids:

   * (p^+_j \in [0,1])
   * (p^-_k \in [0,1])

3. Evaluate grid weights:
   [
   w_{jk} \propto f_{P^+}(p^+*j) f*{P^-}(p^-_k)
   ]

4. Compute implied prevalence:
   [
   q_{jk} = \frac{\hat{q}_{\hat{Y}} - p^-_k}{p^+_j - p^-_k}
   ]

5. Discard or transform invalid cells according to config.

6. Push valid mass onto a 1D prevalence grid.

7. Renormalize posterior mass.

8. Return at least the posterior mean prevalence.

## Preferred implementation

Implement the full discretized posterior over a prevalence grid, not just a weighted expectation.

## Config

Support:

* `n_grid_tpr`
* `n_grid_fpr`
* `q_grid_size`
* `grid_strategy`
* `integration_mode`
* `denominator_epsilon`
* `support_strategy`

Recommended defaults:

* `n_grid_tpr=200`
* `n_grid_fpr=200`
* `q_grid_size=1001`
* `grid_strategy="midpoint"`
* `integration_mode="density"`

## Output

At minimum:

* prevalence vector `[1-q, q]`

Optional diagnostics:

* posterior mean
* posterior variance
* posterior histogram
* credible interval
* invalid/rejected mass

---

# 6.3 Pushdown-ACC point version

## Goal

Provide a non-discretized benchmark-facing Pushdown-ACC method.

This can use:

* posterior expectation under sampling, or
* direct posterior expectation approximation, or
* deterministic plug-in based on posterior means/modes

Preferred default:

* posterior mean estimate of (Q_Y)

Expose config:

* `summary = mean | mode | plug_in`

Recommended default:

* `mean`

For the benchmark, expose it under:

* `pushdown_acc`

---

# 6.4 BayesianCC discrete

## Goal

Implement a discretized inference version of BayesianCC inside QuaPy.

## Strong requirement

Codex must first inspect the existing QuaPy BayesianCC implementation and preserve its modeling assumptions as much as possible.

The main difference should be:

* continuous/implicit inference replaced by
* explicit posterior inference on a prevalence grid

## Required idea

Define prevalence grid:
[
q_1, \dots, q_K \in [0,1]
]

For each grid point:

* compute approximate likelihood of the test sample under the same BayesianCC model used by QuaPy
* combine with prior over prevalence
* normalize to get posterior over prevalence

Return:

* posterior mean prevalence

## Config

Support:

* `q_grid_size`
* `q_prior = uniform | beta`
* `q_prior_alpha`
* `q_prior_beta`
* `log_space`

Recommended defaults:

* `q_grid_size=1001`
* `q_prior="uniform"`
* `log_space=True`

## Output

At minimum:

* prevalence vector `[1-q, q]`

Optional:

* posterior grid
* MAP estimate
* posterior variance
* interval bounds

---

# 7. Dataset requirements

## 7.1 Scope

Use common binary tabular datasets suitable for quantification experiments.

Each dataset must:

* be binary
* be tabular
* have enough data for APP
* be reproducibly loadable
* be clean enough to benchmark without excessive dataset-specific code

## 7.2 Initial shortlist

Good initial candidates:

* breast cancer
* adult
* bank marketing
* ionosphere
* sonar
* spambase
* pima diabetes
* heart disease

Final active list should live in config and be easy to change.

## 7.3 Loading priority

Preferred order:

1. QuaPy utilities if suitable
2. sklearn built-in datasets
3. OpenML with fixed version IDs
4. local cached copies if already present

## 7.4 Preprocessing

Use a robust sklearn preprocessing pipeline:

* `SimpleImputer`
* `OneHotEncoder(handle_unknown="ignore")`
* `StandardScaler` for numeric columns

Make preprocessing deterministic and encapsulated in the classifier pipeline.

---

# 8. Experimental protocol

# 8.1 Splits

Each dataset must be split into:

* train
* validation
* test pool

The validation split is required for ACC/PACC/BayesianCC/pushdown methods.

Suggested default split:

* train: 50%
* validation: 25%
* test pool: 25%

Use stratified splitting.

The APP samples must be drawn **only from the test pool**.

# 8.2 APP settings

Configurable:

* `sample_size`
* `prevalence grid`
* `repeats_per_prevalence`
* `allow_replacement`

Recommended defaults:

* `sample_size=100`
* prevalences from `0.0` to `1.0` in steps of `0.05`
* `repeats_per_prevalence=25`

## 8.3 APP result rows

For each APP sample and method, record:

* dataset
* method
* split seed
* APP seed
* sample id
* target prevalence
* sample size
* predicted prevalence
* AE
* SE
* bias
* runtime
* warning/status flags

---

# 9. Output artifacts

## 9.1 Raw outputs

Write one raw result file per:

* dataset
* method
* split seed
* APP seed

Preferred path:

```text
results/raw/{dataset}/{method}/split_{split_seed}_app_{app_seed}.parquet
```

Each file should contain one row per APP sample.

## 9.2 Aggregate outputs

Produce:

* per-dataset summary
* per-method summary
* per-prevalence summary
* global summary

Store under:

```text
results/aggregated/
```

## 9.3 Metadata

Save per-run metadata including:

* full resolved config
* git hash of main repo
* git hash of `libs/quapy`
* Python version
* package versions
* timestamp

## 9.4 Optional diagnostics

If enabled in config, save diagnostics for new methods:

* posterior variance
* interval bounds
* rejected mass
* denominator instability counts
* posterior summary stats

Avoid storing large full posterior arrays unless explicitly requested.

---

# 10. Snakemake requirements

## 10.1 Required rules

### `all`

Must target:

* all raw result files
* all aggregate summary files

### `run_experiment`

Runs one `(dataset, method, split_seed, app_seed)` job.

Inputs:

* config files
* source scripts
* any needed environment metadata

Outputs:

* one raw result parquet

### `aggregate_results`

Consumes all raw files and writes aggregate summaries.

### `export_environment`

Optional but recommended.
Exports environment/package/git metadata.

## 10.2 Wildcards

Use:

* `{dataset}`
* `{method}`
* `{split_seed}`
* `{app_seed}`

## 10.3 Config-driven design

Do not hardcode benchmark settings in Python or Snakefile logic unless unavoidable.

Read settings from YAML files.

---

# 11. Config schema

Use YAML config files.

A good default experiment config:

```yaml
model:
  name: logistic_regression
  params:
    solver: liblinear
    max_iter: 1000
    C: 1.0

splits:
  train_size: 0.5
  val_size: 0.25
  test_size: 0.25

protocol:
  name: app
  sample_size: 100
  prevalences: [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
  repeats_per_prevalence: 25
  allow_replacement: false

methods:
  cc: {}
  acc: {}
  pcc: {}
  pacc: {}
  bayesian_cc: {}
  mm: {}
  pushdown_acc:
    beta_prior_alpha: 1.0
    beta_prior_beta: 1.0
    denominator_epsilon: 1e-6
    support_strategy: clip
    summary: mean
  pushdown_acc_discrete:
    beta_prior_alpha: 1.0
    beta_prior_beta: 1.0
    denominator_epsilon: 1e-6
    support_strategy: truncate
    n_grid_tpr: 200
    n_grid_fpr: 200
    q_grid_size: 1001
    grid_strategy: midpoint
    integration_mode: density
  bayesian_cc_discrete:
    q_grid_size: 1001
    q_prior: uniform
    q_prior_alpha: 1.0
    q_prior_beta: 1.0
    log_space: true

seeds:
  split_seeds: [0, 1, 2]
  app_seeds: [0, 1, 2]

output:
  save_posteriors: false
  save_metadata: true
  format: parquet
```

---

# 12. Testing requirements

## 12.1 Project tests

Add tests for:

* dataset loading
* split reproducibility
* APP sampling correctness
* metric computation
* result schema
* one end-to-end smoke test

## 12.2 QuaPy tests

Add basic tests for the new quantifiers:

* `fit` works
* `quantify` returns valid prevalence vectors
* outputs sum to 1
* outputs stay in `[0,1]`
* no NaNs on easy cases

## 12.3 Edge cases

Explicitly test:

* `tp=0`
* `fp=0`
* near-zero denominator
* prevalence `0`
* prevalence `1`
* very small APP samples
* all-positive / all-negative predictions

## 12.4 Synthetic sanity checks

Create a synthetic binary dataset where classifier informativeness is controlled and confirm:

* methods run successfully
* prevalence estimates respond sensibly to increasing target prevalence
* discretized methods remain numerically stable

---

# 13. Logging requirements

Use structured logging and record:

* dataset
* method
* split seed
* APP seed
* runtime
* warning counts

For new methods, also track:

* denominator instability events
* invalid grid cell count
* rejected posterior mass
* posterior renormalization flag

Do not fail the whole run because of one problematic APP sample unless unavoidable.
Instead, record a status flag in the output row.

---

# 14. Performance guidance

## 14.1 Priority

* correctness first
* reproducibility second
* vectorization third

## 14.2 Discretized methods

Use NumPy broadcasting instead of Python loops where possible.

## 14.3 Parallelism

Let Snakemake handle parallelism.
Avoid nested multiprocessing inside experiment scripts unless necessary.

## 14.4 Output size

Do not save full posterior arrays by default.

---

# 15. Acceptance criteria

The task is complete when all of the following hold:

1. Snakemake can run the full configured benchmark.
2. Standard methods use QuaPy implementations.
3. New methods are implemented inside `libs/quapy`.
4. Raw outputs are produced for all configured jobs.
5. Aggregate summaries are produced automatically.
6. All predicted prevalences are valid and finite.
7. Tests pass.
8. Metadata captures configs and git hashes.
9. The workflow is reproducible on a clean machine with the uv environment.

---

# 16. Recommended implementation order

## Phase 1

* dataset loaders
* preprocessing pipeline
* method registry for existing QuaPy methods
* APP generation
* metrics
* experiment runner
* Snakemake wiring
* smoke test

## Phase 2

* `PushdownACC`
* `PushdownACCDiscrete`
* unit tests
* synthetic sanity tests

## Phase 3

* `BayesianCCDiscrete`
* diagnostics
* aggregation/reporting polish

## Phase 4

* metadata export
* documentation
* benchmark expansion to more datasets

---

# 17. Concrete constraints for Codex

* Treat the existing repo as the source of truth.
* Do not replace the QuaPy submodule with a pip installation.
* Implement new quantifiers inside `libs/quapy`.
* Keep reusable benchmark code in `src/uaql`.
* Keep `scripts/` thin.
* Use logistic regression, not linear regression.
* Prefer parquet for raw outputs.
* Use YAML configs.
* Keep all seeds explicit.
* Minimize new dependencies.
* Add docstrings and tests for new public code.

---

# 18. Minimal first success target

A good first successful milestone is:

* 3 datasets
* all 9 methods
* 3 split seeds
* 3 APP seeds
* one complete Snakemake run
* raw parquet outputs
* aggregate tables with mean AE, SE, and bias

After that, scale up.

---

# 19. Suggested TODO checklist for Codex

## Repo plumbing

* [ ] Inspect current repo layout and adapt paths to `src/uaql`
* [ ] Inspect the local QuaPy submodule API
* [ ] Verify available built-in quantifier class names

## Benchmark package

* [ ] Implement `src/uaql/config.py`
* [ ] Implement `src/uaql/datasets.py`
* [ ] Implement `src/uaql/preprocessing.py`
* [ ] Implement `src/uaql/methods.py`
* [ ] Implement `src/uaql/protocol.py`
* [ ] Implement `src/uaql/evaluation.py`
* [ ] Implement `src/uaql/results.py`
* [ ] Implement `src/uaql/utils.py`
* [ ] Implement `src/uaql/logging.py`

## Scripts

* [ ] Implement `scripts/run_experiment.py`
* [ ] Implement `scripts/aggregate_results.py`
* [ ] Implement `scripts/export_environment.py`

## Snakemake

* [ ] Implement `Snakefile`
* [ ] Wire YAML configs into rule generation
* [ ] Ensure per-job outputs are deterministic

## QuaPy extension

* [ ] Implement `PushdownACC`
* [ ] Implement `PushdownACCDiscrete`
* [ ] Implement `BayesianCCDiscrete`
* [ ] Add tests/docstrings inside QuaPy

## Tests

* [ ] Add dataset tests
* [ ] Add protocol tests
* [ ] Add metric tests
* [ ] Add smoke benchmark test
* [ ] Add synthetic tests for new methods

## Validation

* [ ] Run one small end-to-end benchmark
* [ ] Verify outputs and metadata
* [ ] Verify no NaNs / invalid prevalences
* [ ] Verify reproducibility across reruns
