from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from uaql.config import load_config_dir
from uaql.experiment import run_single_job
from uaql.results import output_root, raw_result_path

BLUE = "#355FB3"
RED = "#B33535"
BLACK = "#000000"
GRAY = "#8F8F8F"
ORANGE = "#D97706"

EVALUATION_SPECS = {
    "pacc": {
        "title": "PACC vs Pushdown-PACC comparison plots",
        "out_subdir": "pacc",
        "methods": {
            "pcc": {"label": "PCC", "color": BLACK, "shade": False},
            "pacc": {"label": "PACC", "color": BLUE, "shade": False},
            "pushdown_pacc_reject_small_denominator": {"label": "UP-PACC", "color": RED, "shade": True},
            "pushdown_pacc_fisher_030_reject_small_denominator": {
                "label": "UP-PACC Fisher 0.30",
                "color": ORANGE,
                "shade": True,
            },
        },
    },
    "acc": {
        "title": "ACC vs Pushdown-ACC comparison plots",
        "out_subdir": "acc",
        "methods": {
            "cc": {"label": "CC", "color": GRAY, "shade": False},
            "acc": {"label": "ACC", "color": BLACK, "shade": False},
            "bayesian_cc": {"label": "Bayesian CC", "color": RED, "shade": True},
            "mean_finite_sample_pushdown_acc": {
                "label": "FS-UP-ACC",
                "color": BLUE,
                "shade": True,
            },
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ACC and PACC comparison plots")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--experiment-file", default="experiment.yaml")
    parser.add_argument("--out-dir", type=Path, default=None, help="Defaults to <resolved output root>/plots")
    parser.add_argument("--datasets", nargs="*", help="Datasets to plot; defaults to enabled datasets from config")
    parser.add_argument(
        "--evaluations",
        nargs="*",
        choices=sorted(EVALUATION_SPECS),
        default=sorted(EVALUATION_SPECS),
        help="Comparison families to generate",
    )
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--app-seed", type=int, default=0)
    parser.add_argument("--fig-width", type=float, default=5.8, help="Figure width in inches")
    parser.add_argument("--fig-height", type=float, default=5.8, help="Figure height in inches")
    parser.add_argument("--lazy", action="store_true", help="Reuse existing raw results from disk instead of rerunning")
    parser.add_argument("--dry", action="store_true", help="Fail instead of running missing evaluations")
    return parser.parse_args()


def resolve_datasets(config_dir: str, experiment_file: str, selected: list[str] | None) -> list[str]:
    if selected:
        return selected
    cfg = load_config_dir(config_dir, experiment_file=experiment_file)
    return list(cfg.resolved["datasets"].get("enabled", []))


def resolve_out_dir(config_dir: str, experiment_file: str, selected: Path | None) -> Path:
    if selected is not None:
        return selected
    cfg = load_config_dir(config_dir, experiment_file=experiment_file)
    output_cfg = cfg.resolved["output"]
    return output_root(output_cfg["base_dir"], output_cfg.get("namespace")) / "plots"


def collect_results(
    config_dir: str,
    experiment_file: str,
    dataset: str,
    methods: dict[str, dict[str, object]],
    split_seed: int,
    app_seed: int,
    lazy: bool,
    dry: bool = False,
) -> pd.DataFrame:
    cfg = load_config_dir(config_dir, experiment_file=experiment_file)
    output_cfg = cfg.resolved["output"]
    base_dir = output_cfg["base_dir"]
    namespace = output_cfg.get("namespace")
    frames: list[pd.DataFrame] = []
    for method in methods:
        path = raw_result_path(base_dir, dataset, method, split_seed, app_seed, namespace=namespace)
        if lazy:
            if not path.exists():
                if dry:
                    raise FileNotFoundError(f"missing cached result for --lazy: {path}")
                path = run_single_job(
                    config_dir,
                    dataset,
                    method,
                    split_seed=split_seed,
                    app_seed=app_seed,
                    experiment_file=experiment_file,
                )
        else:
            if dry:
                raise ValueError(
                    f"cannot use --dry without --lazy since no results will be available: {method} on {dataset}"
                )
            path = run_single_job(
                config_dir,
                dataset,
                method,
                split_seed=split_seed,
                app_seed=app_seed,
                experiment_file=experiment_file,
            )
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results
        .groupby(["method", "true_prevalence"], as_index=False)[["predicted_prevalence", "ci_low", "ci_high"]]
        .mean()
        .sort_values(["method", "true_prevalence"])
    )
    return summary


def summarize_mae(results: pd.DataFrame) -> pd.Series:
    return results.groupby("method")["AE"].mean()


def summarize_coverage(results: pd.DataFrame) -> pd.Series:
    return results.groupby("method")["COVERED"].mean()


def render_plot(
    summary: pd.DataFrame,
    mae_by_method: pd.Series,
    coverage_by_method: pd.Series,
    method_specs: dict[str, dict[str, object]],
    dataset: str,
    output_path: Path,
    fig_width: float,
    fig_height: float,
) -> None:
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
    })
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle=":", color=GRAY, linewidth=1.4, label="Ground truth", zorder=1)

    for method, spec in method_specs.items():
        group = summary[summary["method"] == method]
        if group.empty:
            continue

        ax.plot(
            group["true_prevalence"],
            group["predicted_prevalence"],
            color=spec["color"],
            linewidth=2.2,
            label=spec["label"],
            zorder=3,
        )

        if spec["shade"]:
            ax.fill_between(
                group["true_prevalence"],
                group["ci_low"],
                group["ci_high"],
                color=spec["color"],
                alpha=0.18,
                linewidth=0,
                zorder=2,
            )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(dataset)
    ax.set_xlabel("True Prevalence")
    ax.set_ylabel("Predicted Prevalence")
    ax.legend(frameon=False, loc="best")

    mae_methods = list(method_specs)
    mae_y_positions = [0.04 + 0.06 * idx for idx in range(len(mae_methods))]
    for method, y_pos in zip(mae_methods, mae_y_positions, strict=True):
        spec = method_specs[method]
        mae = mae_by_method.get(method)
        if pd.notna(mae):
            ax.text(
                0.97,
                y_pos,
                f"{spec['label']} MAE: $\\mathbf{{{float(mae):.3f}}}$",
                color=spec["color"],
                transform=ax.transAxes,
                ha="right",
                va="bottom",
            )

    coverage_y_pos = mae_y_positions[-1] + 0.06
    for method, spec in method_specs.items():
        if not spec["shade"]:
            continue
        coverage = coverage_by_method.get(method)
        if pd.notna(coverage):
            ax.text(
                0.97,
                coverage_y_pos,
                f"{spec['label']} Cov.: $\\mathbf{{{float(coverage):.3f}}}$",
                color=spec["color"],
                transform=ax.transAxes,
                ha="right",
                va="bottom",
            )
            coverage_y_pos += 0.06

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    datasets = resolve_datasets(args.config_dir, args.experiment_file, args.datasets)
    base_out_dir = resolve_out_dir(args.config_dir, args.experiment_file, args.out_dir)
    for evaluation in args.evaluations:
        spec = EVALUATION_SPECS[evaluation]
        method_specs: dict[str, dict[str, object]] = spec["methods"]  # ty:ignore[invalid-assignment]
        out_dir = base_out_dir / spec["out_subdir"]
        for dataset in datasets:
            results = collect_results(
                args.config_dir,
                args.experiment_file,
                dataset,
                methods=method_specs,
                split_seed=args.split_seed,
                app_seed=args.app_seed,
                lazy=args.lazy,
                dry=args.dry,
            )
            summary = summarize_results(results)
            mae_by_method = summarize_mae(results)
            coverage_by_method = summarize_coverage(results)
            output_path = out_dir / f"{dataset}.pdf"
            render_plot(
                summary,
                mae_by_method,
                coverage_by_method,
                method_specs,
                dataset,
                output_path,
                fig_width=args.fig_width,
                fig_height=args.fig_height,
            )
            print(output_path)


if __name__ == "__main__":
    main()
