from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


METHODS = [
    ("cc", r"\acs*{cc}"),
    ("acc", r"\acs*{acc}"),
    ("bayesian_cc", r"\acs*{baycc}"),
    ("mean_finite_sample_pushdown_acc", r"\acs*{fsupacc}"),
]

PER_DATASET_METHODS = [
    ("cc", r"\acs*{cc}"),
    ("acc", r"\acs*{acc}"),
    ("bayesian_cc", r"\acs*{baycc}"),
    ("mean_finite_sample_pushdown_acc", "FUA"),
]

PER_DATASET_METHODS_WITH_DISCRETE_ACC = [
    ("cc", r"\acs*{cc}"),
    ("acc", r"\acs*{acc}"),
    ("discrete_acc", "dACC"),
    ("bayesian_cc", r"\acs*{baycc}"),
    ("mean_finite_sample_pushdown_acc", "FUA"),
]

METRICS = [
    ("AE", r"\acs*{ae}"),
    ("RAE", r"\acs*{rae}"),
    ("KLD", r"\acs*{kld}"),
]

FIGURES_TO_COPY = [
    (
        Path("synthetic_finite_sample_focus/plots/difference_heatmaps/heatmap_diff_MAE__random_finite_target.pdf"),
        Path("synthetic_mae_random_finite_target.pdf"),
    ),
    (
        Path("synthetic_finite_sample_focus/plots/difference_heatmaps/heatmap_diff_MAE__random_population_target.pdf"),
        Path("synthetic_mae_random_population_target.pdf"),
    ),
    (
        Path("synthetic_finite_sample_focus/plots/difference_heatmaps/heatmap_diff_KLD__random_finite_target.pdf"),
        Path("synthetic_kld_random_finite_target.pdf"),
    ),
    (
        Path("synthetic_finite_sample_focus/plots/difference_heatmaps/heatmap_diff_CI_SIZE__random_finite_target.pdf"),
        Path("synthetic_ci_size_random_finite_target.pdf"),
    ),
    (
        Path("synthetic_finite_sample_focus/plots/difference_heatmaps/heatmap_diff_coverage_abs_gap__random_finite_target.pdf"),
        Path("synthetic_coverage_gap_random_finite_target.pdf"),
    ),
]

ONE_SIDED_95_Z = 1.6448536269514722


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare paper-ready tables and figures from experiment results")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing aggregated/ and synthetic_finite_sample_focus/ outputs",
    )
    parser.add_argument(
        "--tables-out-dir",
        type=Path,
        default=Path("paper/tables"),
        help="Directory to write LaTeX table snippets",
    )
    parser.add_argument(
        "--figures-out-dir",
        type=Path,
        default=Path("paper/gfx"),
        help="Directory to copy paper-ready figure PDFs",
    )
    parser.add_argument(
        "--small-sample-results-dir",
        type=Path,
        default=None,
        help="Optional small-sample result directory; defaults to <results-dir>/small_sample when present",
    )
    return parser.parse_args()


def _read_per_dataset(results_dir: Path) -> pd.DataFrame:
    path = results_dir / "aggregated" / "per_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing per-dataset aggregate CSV: {path}")

    df = pd.read_csv(path)
    required = {"dataset", "method", "AE", "AE_STDERR", "RAE", "KLD", "KLD_STDERR", "CI_SIZE", "COVERED"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"per-dataset aggregate is missing required columns: {missing}")

    required_method_keys = list(dict.fromkeys(key for key, _ in [*METHODS, *PER_DATASET_METHODS]))
    optional_method_keys = [key for key, _ in PER_DATASET_METHODS_WITH_DISCRETE_ACC]
    method_keys = list(dict.fromkeys([*required_method_keys, *optional_method_keys]))
    missing_methods = sorted(set(required_method_keys) - set(df["method"]))
    if missing_methods:
        raise ValueError(f"per-dataset aggregate is missing required methods: {missing_methods}")

    return df[df["method"].isin(method_keys)].copy()


def _se(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if len(values) <= 1:
        return float("nan")
    return float(values.std(ddof=1) / math.sqrt(len(values)))


def _format_number(value: float, metric: str | None = None) -> str:
    if pd.isna(value):
        return "--"
    value = float(value)
    if metric == "RAE" and abs(value) >= 1000:
        exponent = int(math.floor(math.log10(abs(value)))) if value != 0 else 0
        mantissa = value / (10**exponent)
        return rf"{mantissa:.2f}\!\times\!10^{{{exponent}}}"
    return f"{value:.3f}"


def _math_cell(value: float, metric: str | None = None, bold: bool = False) -> str:
    text = _format_number(value, metric=metric)
    if text == "--":
        return "--"
    if bold:
        return rf"\textbf{{$ {text} $}}"
    return rf"$ {text} $"


def _mean_se_cell(mean: float, se: float, metric: str | None = None, bold: bool = False) -> str:
    if pd.isna(mean):
        return "--"
    text = rf"{_format_number(mean, metric=metric)} \pm {_format_number(se, metric=metric)}"
    if bold:
        return rf"\textbf{{$ {text} $}}"
    return rf"$ {text} $"


def _format_table_metric_value(value: float) -> str:
    if pd.isna(value):
        return "--"
    return f"{float(value):.3f}"


def _table_metric_cell(value: float, stderr: float | None = None, bold: bool = False) -> str:
    text = _format_table_metric_value(value)
    if text == "--":
        return "--"
    mean_text = rf"\pmb{{{text}}}" if bold else text
    stderr_text = ""
    if stderr is not None and not pd.isna(stderr):
        stderr_text = rf"{{\scriptstyle \pm {_format_table_metric_value(stderr)}}}"
    return rf"${mean_text}{stderr_text}$"


def _center_cell(text: str) -> str:
    return rf"\multicolumn{{1}}{{c}}{{{text}}}"


def _wins_cell(wins: int, total: int, bold: bool = False) -> str:
    value = rf"{wins}/{total}"
    text = rf"$\pmb{{{value}}}$" if bold else rf"${value}$"
    return _center_cell(text)


def _is_not_significantly_higher_than_reference(
    mean: float,
    stderr: float,
    reference_mean: float,
    reference_stderr: float,
) -> bool:
    values = [float(mean), float(stderr), float(reference_mean), float(reference_stderr)]
    if not all(math.isfinite(value) for value in values):
        return False

    mean, stderr, reference_mean, reference_stderr = values
    if stderr < 0 or reference_stderr < 0:
        return False

    difference = mean - reference_mean
    if difference <= 0:
        return True

    difference_stderr = math.sqrt(stderr**2 + reference_stderr**2)
    if difference_stderr == 0:
        return False
    return difference / difference_stderr <= ONE_SIDED_95_Z


def _min_finite_method(values: pd.Series, method_keys: list[str]) -> str | None:
    min_method: str | None = None
    min_value = math.inf
    for method in method_keys:
        value = float(values.loc[method])
        if math.isfinite(value) and value < min_value:
            min_method = method
            min_value = value
    return min_method


def _displayed_metric_number(value: float) -> float:
    return float(_format_table_metric_value(value))


def _rank_summary(df: pd.DataFrame) -> pd.DataFrame:
    method_keys = [key for key, _ in METHODS]
    rows: list[dict[str, float | str]] = []
    for metric, _ in METRICS:
        pivot = df.pivot(index="dataset", columns="method", values=metric).reindex(method_keys, axis=1)
        ranks = pivot.rank(axis=1, method="average", ascending=True)
        for method in method_keys:
            rows.append({
                "metric": metric,
                "method": method,
                "mean_rank": float(ranks[method].mean()),
                "se_rank": _se(ranks[method]),
            })
    return pd.DataFrame(rows)


def write_average_rank_table(
    df: pd.DataFrame,
    out_path: Path,
    benchmark_name: str = "real-data benchmark",
    table_label: str = "tab:real-average-ranks",
) -> None:
    summary = _rank_summary(df)
    best_by_metric = summary.loc[summary.groupby("metric")["mean_rank"].idxmin()].set_index("metric")["method"]
    label_by_method = dict(METHODS)

    lines = [
        r"\begin{table}[t]",
        r"    \centering",
        rf"    \caption{{Average ranks on the {benchmark_name} restricted to hard-classifier methods. Lower ranks are better. Entries are mean rank $\pm$ standard error across datasets.}}",
        rf"    \label{{{table_label}}}",
        r"    \begin{tabular}{lccc}",
        r"        \toprule",
        rf"        Method & {METRICS[0][1]} & {METRICS[1][1]} & {METRICS[2][1]} \\",
        r"        \midrule",
    ]
    for method, method_label in METHODS:
        cells = []
        for metric, _ in METRICS:
            row = summary[(summary["method"] == method) & (summary["metric"] == metric)].iloc[0]
            cells.append(
                _mean_se_cell(
                    float(row["mean_rank"]),
                    float(row["se_rank"]),
                    bold=method == best_by_metric.loc[metric],
                )
            )
        lines.append(f"        {method_label} & " + " & ".join(cells) + r" \\")
    lines.extend([
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _metric_pivots(df: pd.DataFrame, methods: list[tuple[str, str]]) -> dict[str, pd.DataFrame]:
    method_keys = [key for key, _ in methods]
    return {
        metric: df.pivot(index="dataset", columns="method", values=metric).sort_index().reindex(method_keys, axis=1)
        for metric, _ in METRICS
    }


def write_per_dataset_metric_table(
    df: pd.DataFrame,
    out_path: Path,
    caption_subject: str = "Per-dataset real-data",
    table_label: str = "tab:real-per-dataset-metrics",
    methods: list[tuple[str, str]] | None = None,
    caption_method_note: str = r"FUA denotes \acs*{fsupacc}.",
) -> None:
    displayed_metrics = [("AE", r"\acs*{ae}"), ("KLD", r"\acs*{kld}")]
    methods = methods or PER_DATASET_METHODS
    pivots = _metric_pivots(df, methods)
    stderr_pivots = {
        metric: df.pivot(index="dataset", columns="method", values=f"{metric}_STDERR")
        .sort_index()
        .reindex([key for key, _ in methods], axis=1)
        for metric, _ in displayed_metrics
    }
    method_keys = [key for key, _ in methods]
    method_labels = [label for _, label in methods]
    datasets = list(next(iter(pivots.values())).index)
    n_method_cols = len(method_keys)
    n_value_cols = len(displayed_metrics) * n_method_cols

    cmidrules = []
    cmidrule_start = 2
    for _ in displayed_metrics:
        cmidrule_end = cmidrule_start + n_method_cols - 1
        cmidrules.append(rf"\cmidrule(lr){{{cmidrule_start}-{cmidrule_end}}}")
        cmidrule_start = cmidrule_end + 1

    wins = {metric: {method: 0 for method in method_keys} for metric, _ in displayed_metrics}
    lines = [
        r"\begin{table}[t]",
        r"    \centering",
        rf"    \caption{{{caption_subject} point-estimate performance. Entries are means $\pm$ standard errors over repeated APP runs. Lower values are better; bold values mark the minimum-mean method and methods whose mean is not significantly higher than that minimum with one-sided 95\% normal-approximation confidence. The final row reports the number of datasets won or tied by each method under the same criterion. {caption_method_note}}}",
        rf"    \label{{{table_label}}}",
        r"    \scriptsize",
        r"    \setlength{\tabcolsep}{2.1pt}",
        r"    \renewcommand{\arraystretch}{0.92}",
        r"    \resizebox{\textwidth}{!}{%",
        rf"    \begin{{tabular}}{{l{'r' * n_value_cols}}}",
        r"        \toprule",
        "        Dataset & "
        + " & ".join(rf"\multicolumn{{{n_method_cols}}}{{c}}{{{label}}}" for _, label in displayed_metrics)
        + r" \\",
        "        " + "".join(cmidrules),
        "        & "
        + " & ".join(_center_cell(method_label) for _ in displayed_metrics for method_label in method_labels)
        + r" \\",
        r"        \midrule",
    ]

    for dataset in datasets:
        row_cells = []
        for metric, _ in displayed_metrics:
            pivot = pivots[metric]
            stderr_pivot = stderr_pivots[metric]
            reference_method = _min_finite_method(pivot.loc[dataset], method_keys)
            reference_mean = float(pivot.loc[dataset, reference_method]) if reference_method is not None else float("nan")
            reference_stderr = (
                float(stderr_pivot.loc[dataset, reference_method]) if reference_method is not None else float("nan")
            )
            for method in method_keys:
                value = float(pivot.loc[dataset, method])
                stderr = float(stderr_pivot.loc[dataset, method])
                is_win = _is_not_significantly_higher_than_reference(
                    value,
                    stderr,
                    reference_mean,
                    reference_stderr,
                )
                if is_win:
                    wins[metric][method] += 1
                row_cells.append(
                    _table_metric_cell(
                        value,
                        stderr,
                        bold=is_win,
                    )
                )
        lines.append(f"        {dataset} & " + " & ".join(row_cells) + r" \\")

    lines.append(r"        \midrule")
    win_cells = []
    n_datasets = len(datasets)
    for metric, _ in displayed_metrics:
        max_wins = max(wins[metric].values())
        for method in method_keys:
            method_wins = wins[metric][method]
            win_cells.append(_wins_cell(method_wins, n_datasets, bold=method_wins == max_wins))
    lines.append(r"        \# wins or ties & " + " & ".join(win_cells) + r" \\")
    lines.extend([
        r"        \bottomrule",
        r"    \end{tabular}%",
        r"    }",
        r"\end{table}",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_uncertainty_table(
    df: pd.DataFrame,
    out_path: Path,
    caption_subject: str = "Real-data",
    table_label: str = "tab:real-uncertainty",
) -> None:
    interval_methods = [("bayesian_cc", r"\acs*{baycc}"), ("mean_finite_sample_pushdown_acc", r"\acs*{fsupacc}")]
    sub = df[df["method"].isin([key for key, _ in interval_methods])]
    means = sub.groupby("method")[["CI_SIZE", "COVERED"]].mean()
    ses = sub.groupby("method")[["CI_SIZE", "COVERED"]].agg(_se)
    best_width = float(means["CI_SIZE"].min())
    best_coverage_gap = (means["COVERED"] - 0.95).abs().min()

    lines = [
        r"\begin{table}[t]",
        r"    \centering",
        rf"    \caption{{{caption_subject} interval performance. Entries are equal-dataset means $\pm$ standard errors. Coverage is empirical coverage of nominal 95\% intervals.}}",
        rf"    \label{{{table_label}}}",
        r"    \begin{tabular}{lcc}",
        r"        \toprule",
        r"        Method & CI width & Coverage \\",
        r"        \midrule",
    ]
    for method, label in interval_methods:
        width = float(means.loc[method, "CI_SIZE"])
        coverage = float(means.loc[method, "COVERED"])
        width_cell = _mean_se_cell(width, float(ses.loc[method, "CI_SIZE"]), bold=bool(np.isclose(width, best_width)))
        coverage_cell = _mean_se_cell(
            coverage,
            float(ses.loc[method, "COVERED"]),
            bold=np.isclose(abs(coverage - 0.95), best_coverage_gap),
        )
        lines.append(f"        {label} & {width_cell} & {coverage_cell} " + r"\\")
    lines.extend([
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _interval_sensitivity_path(results_dir: Path) -> Path:
    return results_dir / "interval_region_sensitivity" / "small_sample" / "interval_region_sensitivity_summary.csv"


def _read_interval_sensitivity(results_dir: Path) -> pd.DataFrame | None:
    path = _interval_sensitivity_path(results_dir)
    if not path.exists():
        return None

    df = pd.read_csv(path)
    required = {"method", "region", "CI_SIZE", "CI_SIZE_SE", "COVERED", "COVERED_SE"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"interval sensitivity summary is missing required columns: {missing}")
    return df


def write_uncertainty_table_from_interval_sensitivity(
    df: pd.DataFrame,
    out_path: Path,
    region: str,
    caption_subject: str,
    table_label: str,
    interval_description: str,
) -> None:
    interval_methods = [("bayesian_cc", r"\acs*{baycc}"), ("mean_finite_sample_pushdown_acc", r"\acs*{fsupacc}")]
    method_keys = [key for key, _ in interval_methods]
    sub = df[df["method"].isin(method_keys) & df["region"].eq(region)].set_index("method")
    missing_methods = sorted(set(method_keys) - set(sub.index))
    if missing_methods:
        raise ValueError(f"interval sensitivity summary is missing methods for region {region!r}: {missing_methods}")

    best_width = float(sub["CI_SIZE"].min())
    best_coverage_gap = (sub["COVERED"] - 0.95).abs().min()

    lines = [
        r"\begin{table}[t]",
        r"    \centering",
        rf"    \caption{{{caption_subject} {interval_description} posterior credible-interval performance. Entries are equal-dataset means $\pm$ standard errors. Coverage is empirical coverage of nominal 95\% {interval_description} credible intervals.}}",
        rf"    \label{{{table_label}}}",
        r"    \begin{tabular}{lcc}",
        r"        \toprule",
        r"        Method & Credible interval width & Coverage \\",
        r"        \midrule",
    ]
    for method, label in interval_methods:
        row = sub.loc[method]
        width = float(row["CI_SIZE"])
        coverage = float(row["COVERED"])
        width_cell = _mean_se_cell(width, float(row["CI_SIZE_SE"]), bold=bool(np.isclose(width, best_width)))
        coverage_cell = _mean_se_cell(
            coverage,
            float(row["COVERED_SE"]),
            bold=np.isclose(abs(coverage - 0.95), best_coverage_gap),
        )
        lines.append(f"        {label} & {width_cell} & {coverage_cell} " + r"\\")
    lines.extend([
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_companion_csvs(df: pd.DataFrame, tables_out_dir: Path, prefix: str = "real") -> None:
    label_by_method = dict(METHODS)
    rank_summary = _rank_summary(df)
    rank_summary["method_label"] = rank_summary["method"].map(label_by_method)
    rank_summary.to_csv(tables_out_dir / f"{prefix}_average_ranks.csv", index=False)

    metric_cols = [metric for metric, _ in METRICS]
    metric_stderr_cols = [f"{metric}_STDERR" for metric in metric_cols if f"{metric}_STDERR" in df.columns]
    restricted = df[df["method"].isin(label_by_method)][
        ["dataset", "method", *metric_cols, *metric_stderr_cols, "CI_SIZE", "COVERED"]
    ].copy()
    restricted["method_label"] = restricted["method"].map(label_by_method)
    restricted.to_csv(tables_out_dir / f"{prefix}_restricted_per_dataset.csv", index=False)


def write_table_artifacts(
    df: pd.DataFrame,
    tables_out_dir: Path,
    file_prefix: str = "real",
    benchmark_name: str = "real-data benchmark",
    per_dataset_subject: str = "Per-dataset real-data",
    uncertainty_subject: str = "Real-data",
    label_prefix: str = "real",
) -> None:
    write_average_rank_table(
        df,
        tables_out_dir / f"{file_prefix}_average_ranks.tex",
        benchmark_name=benchmark_name,
        table_label=f"tab:{label_prefix}-average-ranks",
    )
    write_per_dataset_metric_table(
        df,
        tables_out_dir / f"{file_prefix}_per_dataset_metrics.tex",
        caption_subject=per_dataset_subject,
        table_label=f"tab:{label_prefix}-per-dataset-metrics",
    )
    write_uncertainty_table(
        df,
        tables_out_dir / f"{file_prefix}_uncertainty.tex",
        caption_subject=uncertainty_subject,
        table_label=f"tab:{label_prefix}-uncertainty",
    )
    write_companion_csvs(df, tables_out_dir, prefix=file_prefix)


def copy_figures(results_dir: Path, figures_out_dir: Path) -> None:
    figures_out_dir.mkdir(parents=True, exist_ok=True)
    for source_rel, dest_rel in FIGURES_TO_COPY:
        source = results_dir / source_rel
        if not source.exists():
            raise FileNotFoundError(f"missing source figure: {source}")
        shutil.copy2(source, figures_out_dir / dest_rel)


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir
    tables_out_dir = args.tables_out_dir
    figures_out_dir = args.figures_out_dir

    tables_out_dir.mkdir(parents=True, exist_ok=True)
    df = _read_per_dataset(results_dir)
    write_table_artifacts(df, tables_out_dir)

    small_sample_results_dir = args.small_sample_results_dir or results_dir / "small_sample"
    if args.small_sample_results_dir is not None or (small_sample_results_dir / "aggregated" / "per_dataset.csv").exists():
        small_df = _read_per_dataset(small_sample_results_dir)
        write_table_artifacts(
            small_df,
            tables_out_dir,
            file_prefix="small_sample_real",
            benchmark_name="small-sample real-data benchmark",
            per_dataset_subject="Per-dataset small-sample real-data",
            uncertainty_subject="Small-sample real-data",
            label_prefix="small-sample-real",
        )
        if "discrete_acc" in set(small_df["method"]):
            write_per_dataset_metric_table(
                small_df,
                tables_out_dir / "small_sample_real_per_dataset_metrics_with_discrete_acc.tex",
                caption_subject="Per-dataset small-sample real-data",
                table_label="tab:small-sample-real-per-dataset-metrics-with-discrete-acc",
                methods=PER_DATASET_METHODS_WITH_DISCRETE_ACC,
                caption_method_note=(
                    r"dACC denotes \acs*{acc} followed by casting to the finite-sample lattice; "
                    r"FUA denotes \acs*{fsupacc}."
                ),
            )
        interval_sensitivity = _read_interval_sensitivity(results_dir)
        if interval_sensitivity is not None:
            write_uncertainty_table_from_interval_sensitivity(
                interval_sensitivity,
                tables_out_dir / "small_sample_real_uncertainty.tex",
                region="intervals",
                caption_subject="Small-sample real-data",
                table_label="tab:small-sample-real-uncertainty",
                interval_description="central",
            )
            write_uncertainty_table_from_interval_sensitivity(
                interval_sensitivity,
                tables_out_dir / "small_sample_real_uncertainty_hpd.tex",
                region="hpd",
                caption_subject="Small-sample real-data",
                table_label="tab:small-sample-real-uncertainty-hpd",
                interval_description="HPD",
            )

    copy_figures(results_dir, figures_out_dir)

    print(f"wrote tables to {tables_out_dir}")
    print(f"copied figures to {figures_out_dir}")


if __name__ == "__main__":
    main()
