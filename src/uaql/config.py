from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class LoadedConfig:
    defaults: dict[str, Any]
    datasets: dict[str, Any]
    methods: dict[str, Any]
    experiment: dict[str, Any]
    resolved: dict[str, Any]


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML at {path} must parse to a mapping")
    return data


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in update.items():
        old = merged.get(key)
        if isinstance(old, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(old, value)
        else:
            merged[key] = value
    return merged


def _validate_resolved_config(config: dict[str, Any]) -> None:
    required_keys = ["model", "splits", "protocol", "methods", "seeds", "output", "datasets"]
    missing = [key for key in required_keys if key not in config]
    if missing:
        raise ValueError(f"missing required config sections: {missing}")

    train_size = float(config["splits"]["train_size"])
    val_size = float(config["splits"]["val_size"])
    test_size = float(config["splits"]["test_size"])
    if abs((train_size + val_size + test_size) - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to 1")


def _resolve_datasets_config(datasets: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    resolved = _deep_merge(datasets, overrides) if overrides else dict(datasets)
    exclude = set(resolved.get("exclude", []) or [])
    if exclude:
        all_datasets = resolved.get("datasets", {})
        enabled = resolved.get("enabled", sorted(all_datasets.keys()))
        resolved["enabled"] = [dataset for dataset in enabled if dataset not in exclude]
    return resolved


def load_config_dir(config_dir: str | Path, experiment_file: str = "experiment.yaml") -> LoadedConfig:
    base = Path(config_dir)
    defaults = _read_yaml(base / "defaults.yaml")
    datasets = _read_yaml(base / "datasets.yaml")
    methods = _read_yaml(base / "methods.yaml")
    experiment = _read_yaml(base / experiment_file)

    resolved = _deep_merge(defaults, experiment)
    dataset_overrides = resolved.get("datasets", {})
    resolved["datasets"] = _resolve_datasets_config(datasets, dataset_overrides)
    resolved["methods"] = _deep_merge(methods.get("methods", {}), resolved.get("methods", {}))
    resolved["enabled_methods"] = methods.get("enabled", list(resolved["methods"].keys()))

    _validate_resolved_config(resolved)
    return LoadedConfig(
        defaults=defaults,
        datasets=datasets,
        methods=methods,
        experiment=experiment,
        resolved=resolved,
    )
