from __future__ import annotations

from pathlib import Path

from uaql.config import load_config_dir


ROOT = Path(__file__).resolve().parents[1]


def test_small_sample_experiment_overrides_defaults():
    cfg = load_config_dir(ROOT / "config", experiment_file="small_sample_experiment.yaml")
    resolved = cfg.resolved

    assert resolved["protocol"]["sample_size"] == 25
    assert len(resolved["protocol"]["prevalences"]) == 26
    assert resolved["protocol"]["prevalences"] == [i / 25 for i in range(26)]
    assert resolved["seeds"]["app_seeds"] == [0]
    assert resolved["output"]["base_dir"] == "results"
    assert resolved["output"]["namespace"] == "small_sample"
    assert "T1A" not in resolved["datasets"]["enabled"]
