from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("aggregate_results", ROOT / "scripts" / "aggregate_results.py")
assert SPEC is not None
aggregate_results = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(aggregate_results)


def test_filter_to_configured_run_removes_stale_app_seeds_and_sample_sizes():
    raw = pd.DataFrame({
        "dataset": ["toy", "toy", "toy", "other"],
        "method": ["cc", "cc", "cc", "cc"],
        "split_seed": [0, 0, 0, 0],
        "app_seed": [0, 1, 0, 0],
        "sample_size": [100, 100, 25, 100],
        "target_prevalence": [0.5, 0.5, 0.5, 0.5],
    })
    resolved = {
        "datasets": {
            "enabled": ["toy"],
            "datasets": {"toy": {"source": "quapy_uci"}},
        },
        "enabled_methods": ["cc"],
        "seeds": {"split_seeds": [0], "app_seeds": [0]},
        "protocol": {"name": "app", "sample_size": 100, "prevalences": [0.5]},
    }

    filtered = aggregate_results._filter_to_configured_run(raw, resolved)

    assert len(filtered) == 1
    assert filtered.iloc[0].to_dict() == raw.iloc[0].to_dict()
