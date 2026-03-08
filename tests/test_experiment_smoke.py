from __future__ import annotations

from pathlib import Path

import pandas as pd

from uaql.experiment import run_single_job
from uaql.results import RAW_COLUMNS


def _write_config_tree(base: Path) -> Path:
    cfg = base / "config"
    cfg.mkdir(parents=True, exist_ok=True)

    (cfg / "defaults.yaml").write_text(
        """
model:
  name: logistic_regression
  params:
    solver: liblinear
    max_iter: 200
    C: 1.0
splits:
  train_size: 0.5
  val_size: 0.25
  test_size: 0.25
protocol:
  name: app
  sample_size: 30
  prevalences: [0.0, 0.5, 1.0]
  repeats_per_prevalence: 2
  allow_replacement: false
seeds:
  split_seeds: [0]
  app_seeds: [0]
output:
  base_dir: """
        + str(base / "results")
        + """
  save_metadata: true
""",
        encoding="utf-8",
    )

    (cfg / "datasets.yaml").write_text(
        """
datasets:
  toy:
    source: synthetic
    n_samples: 250
    n_features: 6
    n_informative: 4
    n_redundant: 1
    random_state: 13
""",
        encoding="utf-8",
    )

    (cfg / "methods.yaml").write_text(
        """
enabled:
  - cc
methods:
  cc: {}
""",
        encoding="utf-8",
    )

    (cfg / "experiment.yaml").write_text("{}\n", encoding="utf-8")
    return cfg


def test_run_single_job_smoke(tmp_path: Path):
    config_dir = _write_config_tree(tmp_path)

    out_path = run_single_job(
        config_dir=config_dir,
        dataset="toy",
        method="cc",
        split_seed=0,
        app_seed=0,
    )

    assert out_path.exists()
    df = pd.read_parquet(out_path)
    assert all(col in df.columns for col in RAW_COLUMNS)
    assert len(df) == 6
    assert (df["predicted_prevalence"].between(0.0, 1.0) | df["predicted_prevalence"].isna()).all()

    metadata = out_path.with_suffix(".metadata.json")
    assert metadata.exists()
