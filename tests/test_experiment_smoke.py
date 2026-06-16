from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from uaql.experiment import run_single_job
from uaql.datasets import DatasetBundle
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


def test_run_single_job_method_suffix_separates_override_results(tmp_path: Path):
    config_dir = _write_config_tree(tmp_path)

    out_path = run_single_job(
        config_dir=config_dir,
        dataset="toy",
        method="cc",
        split_seed=0,
        app_seed=0,
        method_overrides={"custom_value": 1},
        method_suffix="custom",
    )

    assert out_path.parent.name == "cc_custom"
    df = pd.read_parquet(out_path)
    assert df["method"].unique().tolist() == ["cc_custom"]

    metadata = json.loads(out_path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    assert metadata["method"] == "cc"
    assert metadata["result_method"] == "cc_custom"
    assert metadata["method_overrides"] == {"custom_value": 1}


def test_run_single_job_uses_official_protocol_when_dataset_requests_it(tmp_path: Path, monkeypatch):
    def fake_generator():
        yield np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0.8, 0.2])
        yield np.array([[0.5, 0.5]]), np.array([0.1, 0.9])

    bundle = DatasetBundle(
        name="T1A",
        X_train=pd.DataFrame({"x0": [0.0, 1.0], "x1": [1.0, 0.0]}),
        y_train=np.array([0, 1], dtype=int),
        X_val=pd.DataFrame({"x0": [0.25, 0.75], "x1": [0.75, 0.25]}),
        y_val=np.array([0, 1], dtype=int),
        X_test_pool=pd.DataFrame(),
        y_test_pool=np.array([], dtype=int),
        metadata={
            "dataset": "T1A",
            "split_seed": 0,
            "evaluation_protocol": {
                "name": "lequa2022_official",
                "family": "official_generator",
                "evaluation_split": "test",
                "seed_sensitive": False,
            },
        },
        feature_metadata={"columns": ["x0", "x1"], "n_features": 2, "categorical_columns": [], "numeric_columns": ["x0", "x1"]},
        evaluation_artifacts={"test_generator": fake_generator},
    )

    class DummyQuantifier:
        def fit(self, X, y):
            return self

        def quantify(self, X):
            return np.array([0.6, 0.4], dtype=float)

    monkeypatch.setattr(
        "uaql.experiment.load_config_dir",
        lambda *args, **kwargs: SimpleNamespace(
            resolved={
                "methods": {"cc": {}},
                "protocol": {
                    "sample_size": 30,
                    "prevalences": [0.0, 0.5, 1.0],
                    "repeats_per_prevalence": 2,
                    "allow_replacement": False,
                },
                "evaluation": {"confidence_level": 0.95},
                "output": {"base_dir": str(tmp_path / "results"), "save_metadata": False},
            }
        ),
    )
    monkeypatch.setattr("uaql.experiment.load_dataset", lambda *args, **kwargs: bundle)
    monkeypatch.setattr("uaql.experiment.make_classifier", lambda *args, **kwargs: object())
    monkeypatch.setattr("uaql.experiment.make_quantifier", lambda *args, **kwargs: DummyQuantifier())

    out_path = run_single_job(
        config_dir="ignored",
        dataset="T1A",
        method="cc",
        split_seed=0,
        app_seed=99,
    )

    df = pd.read_parquet(out_path)
    assert len(df) == 2
    assert df["sample_id"].tolist() == ["test_0000", "test_0001"]
    assert df["true_prevalence"].tolist() == [0.2, 0.9]
    assert df["target_prevalence"].tolist() == [0.2, 0.9]
    assert df["sample_size"].tolist() == [2, 1]
