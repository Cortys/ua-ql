from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("prepare_paper_artifacts", ROOT / "scripts" / "prepare_paper_artifacts.py")
assert SPEC is not None
prepare_paper_artifacts = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(prepare_paper_artifacts)
write_per_dataset_metric_table = prepare_paper_artifacts.write_per_dataset_metric_table


def test_per_dataset_metric_table_uses_restricted_methods_and_stderr(tmp_path: Path):
    rows = [
        {
            "dataset": "toy",
            "method": "cc",
            "AE": 0.1,
            "AE_STDERR": 0.01,
            "RAE": 0.2,
            "KLD": 0.3,
            "KLD_STDERR": 0.01,
        },
        {
            "dataset": "toy",
            "method": "acc",
            "AE": 0.2,
            "AE_STDERR": 0.01,
            "RAE": 0.3,
            "KLD": 0.4,
            "KLD_STDERR": 0.01,
        },
        {
            "dataset": "toy",
            "method": "bayesian_cc",
            "AE": 0.11,
            "AE_STDERR": 0.01,
            "RAE": 0.9,
            "KLD": 0.31,
            "KLD_STDERR": 0.01,
        },
        {
            "dataset": "toy",
            "method": "mean_finite_sample_pushdown_acc",
            "AE": 1.0,
            "AE_STDERR": 0.01,
            "RAE": 1.1,
            "KLD": 1.0,
            "KLD_STDERR": 0.01,
        },
        {
            "dataset": "toy",
            "method": "pcc",
            "AE": 0.0,
            "AE_STDERR": 0.01,
            "RAE": 0.0,
            "KLD": 0.0,
            "KLD_STDERR": 0.01,
        },
        {
            "dataset": "toy",
            "method": "pacc",
            "AE": 0.0,
            "AE_STDERR": 0.01,
            "RAE": 0.0,
            "KLD": 0.0,
            "KLD_STDERR": 0.01,
        },
        {
            "dataset": "toy",
            "method": "mm",
            "AE": 0.0,
            "AE_STDERR": 0.01,
            "RAE": 0.0,
            "KLD": 0.0,
            "KLD_STDERR": 0.01,
        },
    ]
    out_path = tmp_path / "real_per_dataset_metrics.tex"

    write_per_dataset_metric_table(pd.DataFrame(rows), out_path)

    rendered = out_path.read_text(encoding="utf-8")
    assert r"\acs*{pcc}" not in rendered
    assert r"\acs*{pacc}" not in rendered
    assert r"\acs*{qmm}" not in rendered
    assert r"$\pmb{0.100}{\scriptstyle \pm 0.010}$" in rendered
    assert r"$0.200{\scriptstyle \pm 0.010}$" in rendered
    assert r"$\pmb{0.110}{\scriptstyle \pm 0.010}$" in rendered
    assert r"$1.000{\scriptstyle \pm 0.010}$" in rendered
