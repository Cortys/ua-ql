from __future__ import annotations

import numpy as np
from types import SimpleNamespace

from uaql.datasets import load_dataset


def _config():
    return {
        "datasets": {
            "datasets": {
                "toy": {
                    "source": "synthetic",
                    "n_samples": 400,
                    "n_features": 8,
                    "n_informative": 4,
                    "n_redundant": 1,
                    "random_state": 7,
                }
            }
        },
        "splits": {"train_size": 0.5, "val_size": 0.25, "test_size": 0.25},
    }


def test_load_dataset_binary_and_split_sizes():
    bundle = load_dataset("toy", split_seed=11, config=_config())

    assert set(bundle.y_train.tolist() + bundle.y_val.tolist() + bundle.y_test_pool.tolist()) <= {0, 1}
    assert len(bundle.y_train) == 200
    assert len(bundle.y_val) == 100
    assert len(bundle.y_test_pool) == 100
    assert bundle.metadata["evaluation_protocol"]["name"] == "app"


def test_load_dataset_reproducible_with_same_seed():
    bundle_a = load_dataset("toy", split_seed=3, config=_config())
    bundle_b = load_dataset("toy", split_seed=3, config=_config())

    assert bundle_a.X_train.equals(bundle_b.X_train)
    assert (bundle_a.y_train == bundle_b.y_train).all()


def test_load_dataset_from_lequa2022_training_collection(monkeypatch):
    fake_train = SimpleNamespace(
        instances=np.arange(60, dtype=float).reshape(20, 3),
        labels=np.array([0, 1] * 10, dtype=int),
    )

    monkeypatch.setattr(
        "uaql.datasets.qp.datasets.fetch_lequa2022",
        lambda task: (fake_train, None, None),
    )

    config = {
        "datasets": {"datasets": {"T1A": {"source": "quapy_lequa2022", "task": "T1A"}}},
        "splits": {"train_size": 0.5, "val_size": 0.25, "test_size": 0.25},
    }

    bundle = load_dataset("T1A", split_seed=5, config=config)

    assert bundle.metadata["source"] == "quapy_lequa2022"
    assert bundle.metadata["task"] == "T1A"
    assert bundle.metadata["evaluation_protocol"]["name"] == "lequa2022_official"
    assert bundle.feature_metadata["n_features"] == 3
    assert len(bundle.y_train) + len(bundle.y_val) == 20
    assert len(bundle.y_test_pool) == 0
    assert bundle.metadata["split"]["strategy"] == "train_val_from_training_collection"


def test_load_dataset_from_lequa2024_training_collection(monkeypatch):
    fake_train = SimpleNamespace(
        instances=np.arange(120, dtype=float).reshape(30, 4),
        labels=np.array([0, 1] * 15, dtype=int),
    )

    monkeypatch.setattr(
        "uaql.datasets.qp.datasets.fetch_lequa2024",
        lambda task: (fake_train, None, None),
    )
    monkeypatch.setattr(
        "uaql.datasets.qp.datasets.LEQUA2024_SAMPLE_SIZE",
        {"T1": 250, "T4": 250},
    )

    config = {
        "datasets": {"datasets": {"T1": {"source": "quapy_lequa2024", "task": "T1"}}},
        "splits": {"train_size": 0.5, "val_size": 0.25, "test_size": 0.25},
    }

    bundle = load_dataset("T1", split_seed=7, config=config)

    assert bundle.metadata["source"] == "quapy_lequa2024"
    assert bundle.metadata["task"] == "T1"
    assert bundle.metadata["evaluation_protocol"]["name"] == "lequa2024_official"
    assert bundle.metadata["evaluation_protocol"]["family"] == "official_generator"
    assert bundle.metadata["evaluation_protocol"]["official_sample_size"] == 250
    assert bundle.feature_metadata["n_features"] == 4
    assert len(bundle.y_train) + len(bundle.y_val) == 30
    assert len(bundle.y_test_pool) == 0
