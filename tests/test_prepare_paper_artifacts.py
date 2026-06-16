from __future__ import annotations

import argparse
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
write_table_artifacts = prepare_paper_artifacts.write_table_artifacts
copy_figures = prepare_paper_artifacts.copy_figures


def _paper_rows() -> list[dict[str, float | str]]:
    rows = []
    for method, ae in [
        ("cc", 0.1),
        ("acc", 0.2),
        ("bayesian_cc", 0.11),
        ("mean_finite_sample_pushdown_acc", 0.12),
    ]:
        rows.append({
            "dataset": "toy",
            "method": method,
            "AE": ae,
            "AE_STDERR": 0.01,
            "RAE": ae + 0.1,
            "RAE_STDERR": 0.02,
            "KLD": ae + 0.2,
            "KLD_STDERR": 0.03,
            "CI_SIZE": ae + 0.3,
            "COVERED": 1.0,
        })
    return rows


def _write_per_dataset_csv(results_dir: Path) -> None:
    out_dir = results_dir / "aggregated"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_paper_rows()).to_csv(out_dir / "per_dataset.csv", index=False)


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
    assert r"one-sided 95\% normal-approximation confidence" in rendered
    assert r"\# wins or ties" in rendered
    assert "Avg." not in rendered
    assert r"\multicolumn{1}{c}{\acs*{cc}}" in rendered
    assert r"\multicolumn{1}{c}{FUA}" in rendered


def test_per_dataset_metric_table_wins_row_counts_non_significant_losses(tmp_path: Path):
    rows = []
    values = {
        "d1": {
            "cc": 0.10,
            "acc": 0.20,
            "bayesian_cc": 0.11,
            "mean_finite_sample_pushdown_acc": 1.00,
        },
        "d2": {
            "cc": 0.13,
            "acc": 0.10,
            "bayesian_cc": 0.11,
            "mean_finite_sample_pushdown_acc": 0.12,
        },
    }
    for dataset, method_values in values.items():
        for method, value in method_values.items():
            rows.append({
                "dataset": dataset,
                "method": method,
                "AE": value,
                "AE_STDERR": 0.01,
                "RAE": value,
                "KLD": value,
                "KLD_STDERR": 0.01,
            })
    out_path = tmp_path / "real_per_dataset_metrics.tex"

    write_per_dataset_metric_table(pd.DataFrame(rows), out_path)

    rendered = out_path.read_text(encoding="utf-8")
    expected_cells = (
        r"\# wins or ties & \multicolumn{1}{c}{$1/2$} & \multicolumn{1}{c}{$1/2$} & "
        r"\multicolumn{1}{c}{$\pmb{2/2}$} & \multicolumn{1}{c}{$1/2$} & "
        r"\multicolumn{1}{c}{$1/2$} & \multicolumn{1}{c}{$1/2$} & "
        r"\multicolumn{1}{c}{$\pmb{2/2}$} & \multicolumn{1}{c}{$1/2$}"
    )
    assert expected_cells in rendered


def test_write_table_artifacts_supports_small_sample_prefix(tmp_path: Path):
    write_table_artifacts(
        pd.DataFrame(_paper_rows()),
        tmp_path,
        file_prefix="small_sample_real",
        benchmark_name="small-sample real-data benchmark",
        per_dataset_subject="Per-dataset small-sample real-data",
        uncertainty_subject="Small-sample real-data",
        label_prefix="small-sample-real",
    )

    expected = [
        "small_sample_real_average_ranks.tex",
        "small_sample_real_per_dataset_metrics.tex",
        "small_sample_real_uncertainty.tex",
        "small_sample_real_average_ranks.csv",
        "small_sample_real_restricted_per_dataset.csv",
    ]
    for filename in expected:
        assert (tmp_path / filename).exists()

    rendered = (tmp_path / "small_sample_real_average_ranks.tex").read_text(encoding="utf-8")
    assert "small-sample real-data benchmark" in rendered
    assert r"\label{tab:small-sample-real-average-ranks}" in rendered


def test_main_writes_small_sample_tables_when_results_exist(tmp_path: Path, monkeypatch):
    results_dir = tmp_path / "results"
    tables_out_dir = tmp_path / "paper" / "tables"
    figures_out_dir = tmp_path / "paper" / "gfx"
    _write_per_dataset_csv(results_dir)
    _write_per_dataset_csv(results_dir / "small_sample")

    monkeypatch.setattr(prepare_paper_artifacts, "copy_figures", lambda *args: None)
    monkeypatch.setattr(
        prepare_paper_artifacts,
        "parse_args",
        lambda: argparse.Namespace(
            results_dir=results_dir,
            tables_out_dir=tables_out_dir,
            figures_out_dir=figures_out_dir,
            small_sample_results_dir=None,
        ),
    )

    prepare_paper_artifacts.main()

    assert (tables_out_dir / "real_average_ranks.tex").exists()
    assert (tables_out_dir / "small_sample_real_average_ranks.tex").exists()
    assert (tables_out_dir / "small_sample_real_restricted_per_dataset.csv").exists()


def test_copy_figures_includes_random_finite_interval_plots(tmp_path: Path):
    results_dir = tmp_path / "results"
    figures_out_dir = tmp_path / "paper" / "gfx"
    for source_rel, _ in prepare_paper_artifacts.FIGURES_TO_COPY:
        source = results_dir / source_rel
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"%PDF-1.4\n")

    copy_figures(results_dir, figures_out_dir)

    assert (figures_out_dir / "synthetic_kld_random_finite_target.pdf").exists()
    assert (figures_out_dir / "synthetic_ci_size_random_finite_target.pdf").exists()
    assert (figures_out_dir / "synthetic_coverage_gap_random_finite_target.pdf").exists()
