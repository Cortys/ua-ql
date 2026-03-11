from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import quapy as qp
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test_pool: pd.DataFrame
    y_test_pool: np.ndarray
    metadata: dict[str, Any]
    feature_metadata: dict[str, Any]
    evaluation_artifacts: dict[str, Any] = field(default_factory=dict)


def _to_frame(X: Any) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.reset_index(drop=True)
    if isinstance(X, np.ndarray):
        cols = [f"x{i}" for i in range(X.shape[1])]
        return pd.DataFrame(X, columns=cols)
    return pd.DataFrame(X).reset_index(drop=True)


def _normalize_binary_target(y: Any, positive_label: Any | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    series = pd.Series(y).reset_index(drop=True)
    classes = list(pd.unique(series))
    if len(classes) != 2:
        raise ValueError(f"dataset is not binary; found classes {classes}")

    if positive_label is not None:
        if positive_label not in classes:
            raise ValueError(f"positive_label={positive_label!r} not in observed classes {classes}")
        pos = positive_label
    else:
        pos = sorted(classes, key=lambda v: str(v))[-1]

    y_bin = (series == pos).astype(int).to_numpy(dtype=int)
    metadata = {
        "original_classes": [str(c) for c in classes],
        "positive_label": str(pos),
    }
    return y_bin, metadata


def _split_train_val_test(
    X: pd.DataFrame,
    y: np.ndarray,
    split_seed: int,
    splits_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    train_size = float(splits_cfg["train_size"])
    val_size = float(splits_cfg["val_size"])
    test_size = float(splits_cfg["test_size"])

    X_train, X_rest, y_train, y_rest = train_test_split(
        X,
        y,
        train_size=train_size,
        random_state=split_seed,
        stratify=y,
    )

    val_fraction_of_rest = val_size / (val_size + test_size)
    X_val, X_test_pool, y_val, y_test_pool = train_test_split(
        X_rest,
        y_rest,
        train_size=val_fraction_of_rest,
        random_state=split_seed,
        stratify=y_rest,
    )

    split_meta = {
        "strategy": "train_val_test_pool",
        "requested_train_size": train_size,
        "requested_val_size": val_size,
        "requested_test_size": test_size,
        "effective_train_fraction": train_size,
        "effective_val_fraction": val_size,
        "effective_test_fraction": test_size,
    }
    return X_train, X_val, X_test_pool, y_train, y_val, y_test_pool, split_meta


def _split_train_val_only(
    X: pd.DataFrame,
    y: np.ndarray,
    split_seed: int,
    splits_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    train_size = float(splits_cfg["train_size"])
    val_size = float(splits_cfg["val_size"])
    test_size = float(splits_cfg["test_size"])
    train_val_total = train_size + val_size
    if train_val_total <= 0:
        raise ValueError("train_size + val_size must be positive for official evaluation protocols")

    train_fraction = train_size / train_val_total
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        train_size=train_fraction,
        random_state=split_seed,
        stratify=y,
    )

    X_test_pool = X.iloc[0:0].copy().reset_index(drop=True)
    y_test_pool = np.asarray([], dtype=int)
    split_meta = {
        "strategy": "train_val_from_training_collection",
        "requested_train_size": train_size,
        "requested_val_size": val_size,
        "requested_test_size": test_size,
        "effective_train_fraction": train_fraction,
        "effective_val_fraction": 1.0 - train_fraction,
        "effective_test_fraction": 0.0,
    }
    return X_train, X_val, X_test_pool, y_train, y_val, y_test_pool, split_meta


def _load_dataset_by_source(
    name: str,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any], dict[str, Any], dict[str, Any]]:
    source = cfg.get("source", "quapy_uci")

    if source == "quapy_uci":
        ds_name = cfg.get("dataset_name", name)
        coll = qp.datasets.fetch_UCIBinaryLabelledCollection(ds_name, standardize=False, verbose=False)
        X = _to_frame(coll.instances)
        y = np.asarray(coll.labels)
        protocol_meta = {
            "name": "app",
            "family": "artificial_prevalence_protocol",
            "seed_sensitive": True,
            "supports_replacement": True,
        }
        return X, y, {"source": source, "dataset_name": ds_name}, protocol_meta, {}

    if source == "sklearn_builtin":
        if cfg.get("dataset_name", name) != "breast_cancer":
            raise ValueError("only sklearn breast_cancer is implemented for sklearn_builtin source")
        bunch = load_breast_cancer(as_frame=True)
        X = bunch.data.reset_index(drop=True)
        y = np.asarray(bunch.target)
        protocol_meta = {
            "name": "app",
            "family": "artificial_prevalence_protocol",
            "seed_sensitive": True,
            "supports_replacement": True,
        }
        return X, y, {"source": source, "dataset_name": "breast_cancer"}, protocol_meta, {}

    if source == "quapy_lequa2022":
        task = cfg.get("task", name)
        train, val_generator, test_generator = qp.datasets.fetch_lequa2022(task)
        X = _to_frame(train.instances)
        y = np.asarray(train.labels)
        protocol_meta = {
            "name": "lequa2022_official",
            "family": "official_generator",
            "evaluation_split": cfg.get("evaluation_split", "test"),
            "seed_sensitive": False,
            "supports_app": False,
            "official_sample_size": int(qp.datasets.LEQUA2022_SAMPLE_SIZE[task]),
        }
        return (
            X,
            y,
            {"source": source, "dataset_name": task, "task": task},
            protocol_meta,
            {
                "validation_generator": val_generator,
                "test_generator": test_generator,
            },
        )

    if source == "quapy_lequa2024":
        task = cfg.get("task", name)
        if task not in {"T1", "T4"}:
            raise ValueError(
                f"quapy_lequa2024 currently supports only binary tasks T1 and T4; received {task!r}"
            )
        train, val_generator, test_generator = qp.datasets.fetch_lequa2024(task)
        X = _to_frame(train.instances)
        y = np.asarray(train.labels)
        protocol_meta = {
            "name": "lequa2024_official",
            "family": "official_generator",
            "evaluation_split": cfg.get("evaluation_split", "test"),
            "seed_sensitive": False,
            "supports_app": False,
            "official_sample_size": int(qp.datasets.LEQUA2024_SAMPLE_SIZE[task]),
        }
        return (
            X,
            y,
            {"source": source, "dataset_name": task, "task": task},
            protocol_meta,
            {
                "validation_generator": val_generator,
                "test_generator": test_generator,
            },
        )

    if source == "synthetic":
        X, y = make_classification(
            n_samples=int(cfg.get("n_samples", 500)),
            n_features=int(cfg.get("n_features", 10)),
            n_informative=int(cfg.get("n_informative", 5)),
            n_redundant=int(cfg.get("n_redundant", 1)),
            random_state=int(cfg.get("random_state", 0)),
            weights=cfg.get("weights", [0.5, 0.5]),
        )
        protocol_meta = {
            "name": "app",
            "family": "artificial_prevalence_protocol",
            "seed_sensitive": True,
            "supports_replacement": True,
        }
        return _to_frame(X), np.asarray(y), {"source": source, "dataset_name": name}, protocol_meta, {}

    raise ValueError(f"unsupported dataset source {source}")


def load_dataset(name: str, split_seed: int, config: dict[str, Any]) -> DatasetBundle:
    dataset_cfg = config["datasets"]["datasets"][name]
    X, y_raw, dataset_meta, evaluation_protocol, evaluation_artifacts = _load_dataset_by_source(name, dataset_cfg)

    y, y_meta = _normalize_binary_target(y_raw, positive_label=dataset_cfg.get("positive_label"))

    splits_cfg = config["splits"]
    if evaluation_protocol["name"] == "app":
        X_train, X_val, X_test_pool, y_train, y_val, y_test_pool, split_meta = _split_train_val_test(
            X,
            y,
            split_seed=split_seed,
            splits_cfg=splits_cfg,
        )
    else:
        X_train, X_val, X_test_pool, y_train, y_val, y_test_pool, split_meta = _split_train_val_only(
            X,
            y,
            split_seed=split_seed,
            splits_cfg=splits_cfg,
        )

    feature_metadata = {
        "n_features": int(X.shape[1]),
        "columns": [str(c) for c in X.columns],
        "categorical_columns": [c for c in X.columns if str(X[c].dtype) in {"object", "category", "bool"}],
        "numeric_columns": [c for c in X.columns if str(X[c].dtype) not in {"object", "category", "bool"}],
    }

    metadata = {
        "dataset": name,
        "split_seed": int(split_seed),
        "split": split_meta,
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test_pool": int(len(y_test_pool)),
        "evaluation_protocol": evaluation_protocol,
        **dataset_meta,
        **y_meta,
    }

    return DatasetBundle(
        name=name,
        X_train=X_train.reset_index(drop=True),
        y_train=np.asarray(y_train, dtype=int),
        X_val=X_val.reset_index(drop=True),
        y_val=np.asarray(y_val, dtype=int),
        X_test_pool=X_test_pool.reset_index(drop=True),
        y_test_pool=np.asarray(y_test_pool, dtype=int),
        metadata=metadata,
        feature_metadata=feature_metadata,
        evaluation_artifacts=evaluation_artifacts,
    )
