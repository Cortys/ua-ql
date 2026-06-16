from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
import numpy as np
import pandas as pd

from uaql.synthetic_experiment import SyntheticRunConfig, _ensure_prediction_metrics, _fit_and_evaluate_method


ScenarioName = Literal["fixed_finite_target", "random_finite_target", "random_population_target"]
ParallelBackend = Literal["process", "thread"]

METHODS = ["cc", "acc", "bayesian_cc", "mean_finite_sample_pushdown_acc"]
BAYESIAN_CC = "bayesian_cc"
FS_ACC = "mean_finite_sample_pushdown_acc"

BLUE = "#355FB3"
RED = "#B33535"
BLACK = "#000000"
GRAY = "#8F8F8F"
ORANGE = "#D97706"

METHOD_SPECS = {
    "cc": {"label": "CC", "color": GRAY, "shade": False},
    "acc": {"label": "ACC", "color": BLACK, "shade": False},
    "bayesian_cc": {"label": "Bayesian CC", "color": RED, "shade": True},
    "mean_finite_sample_pushdown_acc": {"label": "FS-UP-ACC", "color": BLUE, "shade": True},
}

SCENARIO_LABELS = {
    "fixed_finite_target": "Fixed count, finite target",
    "random_finite_target": "Random count, finite target",
    "random_population_target": "Random count, population target",
}

DEFAULT_SCENARIOS: tuple[ScenarioName, ...] = (
    "fixed_finite_target",
    "random_finite_target",
    "random_population_target",
)
DEFAULT_TPR_FPR_PAIRS = [
    (1.00, 0.00),
    (0.98, 0.02),
    (0.95, 0.05),
    (0.92, 0.08),
    (0.90, 0.10),
    (0.80, 0.20),
    (0.70, 0.30),
]
# DEFAULT_SAMPLE_SIZES = [10, 15, 20, 25, 30, 40, 50, 75, 100, 250, 500, 1000]
DEFAULT_SAMPLE_SIZES = [10, 25, 50, 100, 250, 500, 1000]
DEFAULT_PREVALENCES = [0.00, 0.04, 0.08, 0.20, 0.50, 0.80, 0.92, 0.96, 1.00]
# DEFAULT_PREVALENCES = [
#     0.00,
#     0.05,
#     0.1,
#     0.15,
#     0.2,
#     0.25,
#     0.3,
#     0.35,
#     0.4,
#     0.45,
#     0.5,
#     0.55,
#     0.6,
#     0.65,
#     0.7,
#     0.75,
#     0.8,
#     0.85,
#     0.9,
#     0.95,
#     1.00,
# ]

QUICK_TPR_FPR_PAIRS = [(1.00, 0.00), (0.98, 0.02), (0.80, 0.20)]
QUICK_SAMPLE_SIZES = [10, 25]
QUICK_PREVALENCES = [0.04, 0.20, 0.50, 0.80, 0.96]


@dataclass(frozen=True)
class FocusConfig:
    scenarios: tuple[ScenarioName, ...]
    tpr_fpr_pairs: tuple[tuple[float, float], ...]
    sample_sizes: tuple[int, ...]
    calibration_size: int
    prevalences: tuple[float, ...]
    repeats: int
    seed: int
    confidence_level: float
    posterior_samples: int
    q_grid_size: int
    pushdown_beta_prior: float
    denominator_epsilon: float
    n_jobs: int
    parallel_backend: ParallelBackend


def _log(message: str) -> None:
    print(message, flush=True)


def _validate_probability(name: str, value: float) -> None:
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")


def _validate_config(config: FocusConfig) -> None:
    if not config.scenarios:
        raise ValueError("at least one scenario is required")
    if config.repeats <= 0:
        raise ValueError("repeats must be positive")
    if config.calibration_size <= 0:
        raise ValueError("calibration_size must be positive")
    if config.posterior_samples <= 0:
        raise ValueError("posterior_samples must be positive")
    if config.q_grid_size <= 2:
        raise ValueError("q_grid_size must be > 2")
    if config.pushdown_beta_prior <= 0:
        raise ValueError("pushdown_beta_prior must be positive")
    if config.denominator_epsilon <= 0:
        raise ValueError("denominator_epsilon must be positive")
    if config.n_jobs <= 0:
        raise ValueError("n_jobs must be positive")
    if config.parallel_backend not in {"process", "thread"}:
        raise ValueError("parallel_backend must be one of {'process', 'thread'}")
    if not 0.0 < config.confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")
    for scenario in config.scenarios:
        if scenario not in SCENARIO_LABELS:
            raise ValueError(f"unsupported scenario {scenario!r}")
    for sample_size in config.sample_sizes:
        if sample_size <= 0:
            raise ValueError("sample sizes must be positive")
    for prevalence in config.prevalences:
        _validate_probability("prevalence", prevalence)
    for tpr, fpr in config.tpr_fpr_pairs:
        _validate_probability("tpr", tpr)
        _validate_probability("fpr", fpr)
        if tpr <= fpr:
            raise ValueError(f"expected tpr > fpr, got tpr={tpr}, fpr={fpr}")


def _synthetic_run_config(config: FocusConfig) -> SyntheticRunConfig:
    return SyntheticRunConfig(
        protocols=("fixed_prevalence",),
        tpr_fpr_pairs=config.tpr_fpr_pairs,
        sample_sizes=config.sample_sizes,
        calibration_sizes=(config.calibration_size,),
        prevalences=config.prevalences,
        repeats=config.repeats,
        seed=config.seed,
        confidence_level=config.confidence_level,
        posterior_samples=config.posterior_samples,
        q_grid_size=config.q_grid_size,
        pushdown_beta_prior=config.pushdown_beta_prior,
        denominator_epsilon=config.denominator_epsilon,
        n_jobs=1,
        parallel_backend="process",
    )


def _posterior_seed(task_seed: int, method_index: int) -> int:
    return int((task_seed + 1_000_003 * (method_index + 1)) % (2**32))


def _draw_counts(
    scenario: ScenarioName,
    prevalence: float,
    sample_size: int,
    tpr: float,
    fpr: float,
    rng: np.random.Generator,
) -> tuple[int, int, float, float, float, str]:
    if scenario == "fixed_finite_target":
        true_positive_count = int(np.clip(np.floor(prevalence * sample_size + 0.5), 0, sample_size))
        finite_prevalence = true_positive_count / sample_size
        population_prevalence = finite_prevalence
        target_prevalence = finite_prevalence
        target_type = "finite"
    elif scenario in {"random_finite_target", "random_population_target"}:
        true_positive_count = int(rng.binomial(sample_size, prevalence))
        finite_prevalence = true_positive_count / sample_size
        population_prevalence = prevalence
        if scenario == "random_finite_target":
            target_prevalence = finite_prevalence
            target_type = "finite"
        else:
            target_prevalence = population_prevalence
            target_type = "population"
    else:
        raise ValueError(f"unsupported scenario {scenario!r}")

    predicted_from_positive = int(rng.binomial(true_positive_count, tpr))
    predicted_from_negative = int(rng.binomial(sample_size - true_positive_count, fpr))
    predicted_positive_count = predicted_from_positive + predicted_from_negative
    return (
        true_positive_count,
        predicted_positive_count,
        finite_prevalence,
        population_prevalence,
        target_prevalence,
        target_type,
    )


def _interval_covered(ci_low: float, ci_high: float, target: float) -> float:
    if np.isfinite(ci_low) and np.isfinite(ci_high):
        return float(ci_low <= target <= ci_high)
    return float("nan")


def _evaluate_setting(
    *,
    scenario: ScenarioName,
    prevalence: float,
    sample_size: int,
    calibration_size: int,
    tpr: float,
    fpr: float,
    repeat: int,
    task_seed: int,
    method_config: SyntheticRunConfig,
) -> list[dict[str, float | int | str]]:
    rng = np.random.default_rng(task_seed)
    (
        true_positive_count,
        predicted_positive_count,
        finite_prevalence,
        population_prevalence,
        target_prevalence,
        target_type,
    ) = _draw_counts(scenario, prevalence, sample_size, tpr, fpr, rng)
    tp_cal = int(rng.binomial(calibration_size, tpr))
    fp_cal = int(rng.binomial(calibration_size, fpr))

    base_row = {
        "scenario": scenario,
        "target_type": target_type,
        "requested_prevalence": float(prevalence),
        "target_prevalence": float(target_prevalence),
        "finite_prevalence": float(finite_prevalence),
        "population_prevalence": float(population_prevalence),
        "true_positive_count": int(true_positive_count),
        "predicted_positive_count": int(predicted_positive_count),
        "predicted_positive_prevalence": float(predicted_positive_count / sample_size),
        "sample_size": int(sample_size),
        "calibration_size": int(calibration_size),
        "tpr": float(tpr),
        "fpr": float(fpr),
        "separation": float(tpr - fpr),
        "tp_cal": int(tp_cal),
        "fn_cal": int(calibration_size - tp_cal),
        "fp_cal": int(fp_cal),
        "tn_cal": int(calibration_size - fp_cal),
        "repeat": int(repeat),
        "task_seed": int(task_seed),
        "confidence_level": float(method_config.confidence_level),
    }

    rows: list[dict[str, float | int | str]] = []
    for method_index, method in enumerate(METHODS):
        method_row = _fit_and_evaluate_method(
            method=method,
            target=target_prevalence,
            true_positive_count=true_positive_count,
            predicted_positive_count=predicted_positive_count,
            sample_size=sample_size,
            tp_cal=tp_cal,
            fp_cal=fp_cal,
            calibration_size=calibration_size,
            config=method_config,
            posterior_seed=_posterior_seed(task_seed, method_index),
        )
        pred = float(method_row["predicted_prevalence"])
        ci_low = float(method_row["ci_low"])
        ci_high = float(method_row["ci_high"])
        rows.append({
            **base_row,
            **method_row,
            "AE_finite": float(abs(pred - finite_prevalence)),
            "AE_population": float(abs(pred - population_prevalence)),
            "COVERED_finite": _interval_covered(ci_low, ci_high, finite_prevalence),
            "COVERED_population": _interval_covered(ci_low, ci_high, population_prevalence),
        })
    return rows


def _evaluate_task_spec(
    task_spec: tuple[ScenarioName, float, int, float, float, int, int],
    calibration_size: int,
    method_config: SyntheticRunConfig,
) -> list[dict[str, float | int | str]]:
    scenario, prevalence, sample_size, tpr, fpr, repeat, task_seed = task_spec
    return _evaluate_setting(
        scenario=scenario,
        prevalence=prevalence,
        sample_size=sample_size,
        calibration_size=calibration_size,
        tpr=tpr,
        fpr=fpr,
        repeat=repeat,
        task_seed=task_seed,
        method_config=method_config,
    )


def _generate_task_specs(config: FocusConfig) -> list[tuple[ScenarioName, float, int, float, float, int, int]]:
    specs = [
        (scenario, prevalence, sample_size, tpr, fpr, repeat)
        for scenario in config.scenarios
        for tpr, fpr in config.tpr_fpr_pairs
        for sample_size in config.sample_sizes
        for prevalence in config.prevalences
        for repeat in range(config.repeats)
    ]
    seed_sequence = np.random.SeedSequence(config.seed)
    task_seeds = seed_sequence.spawn(len(specs))
    return [
        (*spec, int(seed.generate_state(1, dtype=np.uint32)[0])) for spec, seed in zip(specs, task_seeds, strict=True)
    ]


def run_focus_experiment(config: FocusConfig) -> pd.DataFrame:
    _validate_config(config)
    method_config = _synthetic_run_config(config)
    task_specs = _generate_task_specs(config)
    progress_step = max(1, min(100, len(task_specs) // 20 if len(task_specs) >= 20 else 1))
    _log(
        "starting finite-sample focus experiment: "
        f"scenarios={','.join(config.scenarios)}, channels={len(config.tpr_fpr_pairs)}, "
        f"sample_sizes={list(config.sample_sizes)}, prevalences={len(config.prevalences)}, "
        f"repeats={config.repeats}, tasks={len(task_specs)}, methods={len(METHODS)}, "
        f"n_jobs={config.n_jobs}, backend={config.parallel_backend}"
    )

    rows: list[dict[str, float | int | str]] = []
    if config.n_jobs == 1:
        for index, task_spec in enumerate(task_specs, start=1):
            rows.extend(_evaluate_task_spec(task_spec, config.calibration_size, method_config))
            if index == len(task_specs) or index % progress_step == 0:
                _log(f"completed {index}/{len(task_specs)} focus tasks")
    else:
        executor_cls = ProcessPoolExecutor if config.parallel_backend == "process" else ThreadPoolExecutor
        completed = 0
        with executor_cls(max_workers=config.n_jobs) as executor:
            futures = [
                executor.submit(_evaluate_task_spec, task_spec, config.calibration_size, method_config)
                for task_spec in task_specs
            ]
            for future in as_completed(futures):
                rows.extend(future.result())
                completed += 1
                if completed == len(task_specs) or completed % progress_step == 0:
                    _log(f"completed {completed}/{len(task_specs)} focus tasks")

    results = pd.DataFrame(rows).sort_values(
        [
            "scenario",
            "tpr",
            "fpr",
            "sample_size",
            "requested_prevalence",
            "repeat",
            "method",
        ],
        ignore_index=True,
    )
    _log(f"completed finite-sample focus experiment: {len(results)} rows")
    return results


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "scenario",
        "target_type",
        "method",
        "requested_prevalence",
        "sample_size",
        "calibration_size",
        "tpr",
        "fpr",
        "separation",
        "confidence_level",
    ]
    summary = (
        results
        .groupby(group_cols, as_index=False)
        .agg(
            n=("AE", "size"),
            mean_target_prevalence=("target_prevalence", "mean"),
            mean_finite_prevalence=("finite_prevalence", "mean"),
            mean_population_prevalence=("population_prevalence", "mean"),
            mean_predicted_prevalence=("predicted_prevalence", "mean"),
            MAE=("AE", "mean"),
            MRAE=("RAE", "mean"),
            KLD=("KLD", "mean"),
            MSE=("SE", "mean"),
            bias=("bias", "mean"),
            mean_ci_low=("ci_low", "mean"),
            mean_ci_high=("ci_high", "mean"),
            CI_SIZE=("CI_SIZE", "mean"),
            COVERED=("COVERED", "mean"),
            MAE_finite=("AE_finite", "mean"),
            MAE_population=("AE_population", "mean"),
            COVERED_finite=("COVERED_finite", "mean"),
            COVERED_population=("COVERED_population", "mean"),
            posterior_mass_true_count=("posterior_mass_true_count", "mean"),
        )
        .sort_values(group_cols)
    )
    summary["coverage_gap"] = summary["COVERED"] - summary["confidence_level"]
    summary["coverage_abs_gap"] = summary["coverage_gap"].abs()
    return summary


def _setup_plot_style() -> None:
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 120,
    })


def _save_pdf(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="pdf", bbox_inches="tight", pad_inches=0.08)


def _method_label(method: str) -> str:
    spec = METHOD_SPECS.get(method)
    return str(spec["label"]) if spec is not None else method


def _channel_label(tpr: float, fpr: float) -> str:
    return f"{tpr:.2f}/{fpr:.2f}\nDelta={tpr - fpr:.2f}"


def _relative_luminance(color: tuple[float, float, float, float]) -> float:
    channels = []
    for value in color[:3]:
        channels.append(value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def plot_difference_heatmaps(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    _setup_plot_style()
    _log("generating finite-sample difference heatmaps")
    paths: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_for_heatmaps = summary.copy()
    non_extreme_prevalence = summary_for_heatmaps["requested_prevalence"].between(0.0, 1.0, inclusive="neither")
    summary_for_heatmaps["MRAE_non_extreme"] = summary_for_heatmaps["MRAE"].where(non_extreme_prevalence)

    agg = (
        summary_for_heatmaps
        .groupby(["scenario", "method", "sample_size", "tpr", "fpr", "separation"], as_index=False)
        .agg(
            MAE=("MAE", "mean"),
            MRAE=("MRAE_non_extreme", "mean"),
            KLD=("KLD", "mean"),
            CI_SIZE=("CI_SIZE", "mean"),
            coverage_abs_gap=("coverage_abs_gap", "mean"),
        )
        .sort_values(["scenario", "sample_size", "separation", "tpr", "fpr", "method"])
    )
    metrics = {
        "MAE": "MAE",
        "MRAE": "MRAE (excluding p=0/1)",
        "KLD": "KLD",
        "CI_SIZE": "CI size",
        "coverage_abs_gap": "absolute coverage gap",
    }

    for scenario in sorted(agg["scenario"].unique()):
        scenario_frame = agg[agg["scenario"] == scenario]
        index_cols = ["sample_size", "tpr", "fpr", "separation"]
        bayes = scenario_frame[scenario_frame["method"] == BAYESIAN_CC].set_index(index_cols)
        fs = scenario_frame[scenario_frame["method"] == FS_ACC].set_index(index_cols)
        common_index = bayes.index.intersection(fs.index)
        if common_index.empty:
            continue

        channels = (
            scenario_frame[["tpr", "fpr", "separation"]]
            .drop_duplicates()
            .sort_values(["separation", "tpr", "fpr"], ascending=[False, False, True])
        )
        channel_labels = [_channel_label(float(row.tpr), float(row.fpr)) for row in channels.itertuples()]
        sample_sizes = sorted(scenario_frame["sample_size"].unique())

        for metric, metric_label in metrics.items():
            diff = (fs.loc[common_index, metric] - bayes.loc[common_index, metric]).reset_index(name="diff")
            diff["channel_label"] = [_channel_label(float(row.tpr), float(row.fpr)) for row in diff.itertuples()]
            pivot = diff.pivot(index="channel_label", columns="sample_size", values="diff")
            pivot = pivot.reindex(index=channel_labels, columns=sample_sizes)
            values = pivot.to_numpy(dtype=float)
            finite_values = values[np.isfinite(values)]
            limit = float(np.max(np.abs(finite_values))) if finite_values.size else 1.0
            limit = max(limit, 1e-9)

            fig, ax = plt.subplots(figsize=(1.1 * len(sample_sizes) + 2.4, 0.55 * len(channel_labels) + 1.8))
            cmap = LinearSegmentedColormap.from_list(
                "fs_bayes_advantage",
                [to_rgb(BLUE), (1.0, 1.0, 1.0), to_rgb(RED)],
            )
            norm = Normalize(vmin=-limit, vmax=limit)
            image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, aspect="auto")
            ax.set_xticks(np.arange(len(sample_sizes)))
            ax.set_xticklabels([str(int(size)) for size in sample_sizes], fontsize=12)
            ax.set_yticks(np.arange(len(channel_labels)))
            ax.set_yticklabels(channel_labels, fontsize=12)
            ax.set_xlabel("test sample size", fontsize=14)
            ax.set_ylabel("TPR/FPR", fontsize=14)
            ax.set_title(f"FS-UP-ACC minus Bayesian CC: {metric_label}", fontsize=16)
            for row_idx in range(values.shape[0]):
                for col_idx in range(values.shape[1]):
                    value = values[row_idx, col_idx]
                    if np.isfinite(value):
                        text_color = "white" if _relative_luminance(cmap(norm(value))) < 0.35 else "black"
                        ax.text(
                            col_idx,
                            row_idx,
                            f"{value:.3f}",
                            ha="center",
                            va="center",
                            fontsize=11.5,
                            color=text_color,
                        )
            colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            colorbar.ax.tick_params(labelsize=12)
            fig.tight_layout()
            path = out_dir / f"heatmap_diff_{metric}__{scenario}.pdf"
            _save_pdf(fig, path)
            plt.close(fig)
            paths.append(path)
    return paths


def plot_prevalence_sweeps(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    _setup_plot_style()
    _log("generating focused prevalence sweep plots")
    paths: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    setting_cols = ["scenario", "sample_size", "tpr", "fpr"]
    settings = summary[setting_cols].drop_duplicates().sort_values(setting_cols)
    for setting in settings.itertuples(index=False):
        frame = summary[
            summary["scenario"].eq(setting.scenario)
            & summary["sample_size"].eq(setting.sample_size)
            & summary["tpr"].eq(setting.tpr)
            & summary["fpr"].eq(setting.fpr)
        ]
        fig, ax = plt.subplots(figsize=(5.8, 5.8))
        ax.plot([0.0, 1.0], [0.0, 1.0], linestyle=":", color=GRAY, linewidth=1.4, label="Ground truth", zorder=1)

        for method in METHODS:
            method_frame = frame[frame["method"] == method]
            if method_frame.empty:
                continue
            group = (
                method_frame
                .groupby("mean_target_prevalence", as_index=False)
                .agg(
                    mean_predicted_prevalence=("mean_predicted_prevalence", "mean"),
                    mean_ci_low=("mean_ci_low", "mean"),
                    mean_ci_high=("mean_ci_high", "mean"),
                )
                .sort_values("mean_target_prevalence")
            )
            spec = METHOD_SPECS[method]
            ax.plot(
                group["mean_target_prevalence"],
                group["mean_predicted_prevalence"],
                color=spec["color"],
                linewidth=2.2,
                label=spec["label"],
                zorder=3,
            )
            if spec["shade"]:
                ax.fill_between(
                    group["mean_target_prevalence"],
                    group["mean_ci_low"],
                    group["mean_ci_high"],
                    color=spec["color"],
                    alpha=0.18,
                    linewidth=0,
                    zorder=2,
                )

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Target prevalence")
        ax.set_ylabel("Predicted prevalence")
        ax.set_title(
            f"{SCENARIO_LABELS.get(setting.scenario, setting.scenario)} | "
            f"m={int(setting.sample_size)}, TPR={setting.tpr:.2f}, FPR={setting.fpr:.2f}"
        )
        ax.legend(loc="best", frameon=False)

        mae_by_method = frame.groupby("method")["MAE"].mean()
        coverage_by_method = frame.groupby("method")["COVERED"].mean()
        ci_by_method = frame.groupby("method")["CI_SIZE"].mean()
        y_pos = 0.04
        for method in METHODS:
            spec = METHOD_SPECS[method]
            mae = mae_by_method.get(method)
            if pd.notna(mae):
                ax.text(
                    0.97,
                    y_pos,
                    f"{spec['label']} MAE: {float(mae):.3f}",
                    color=spec["color"],
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                )
                y_pos += 0.055
        for method in [BAYESIAN_CC, FS_ACC]:
            spec = METHOD_SPECS[method]
            coverage = coverage_by_method.get(method)
            ci_size = ci_by_method.get(method)
            if pd.notna(coverage) and pd.notna(ci_size):
                ax.text(
                    0.97,
                    y_pos,
                    f"{spec['label']} cov/width: {float(coverage):.3f}/{float(ci_size):.3f}",
                    color=spec["color"],
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                )
                y_pos += 0.055

        fig.tight_layout()
        path = out_dir / (
            f"prevalence_sweep__{setting.scenario}__m{int(setting.sample_size)}"
            f"__tpr{setting.tpr:.2f}__fpr{setting.fpr:.2f}.pdf"
        )
        _save_pdf(fig, path)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_size_curves(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    _setup_plot_style()
    _log("generating focused sample-size curve plots")
    paths: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    aggregated = (
        summary
        .groupby(["scenario", "method", "sample_size", "tpr", "fpr", "separation"], as_index=False)
        .agg(MAE=("MAE", "mean"), CI_SIZE=("CI_SIZE", "mean"), coverage_abs_gap=("coverage_abs_gap", "mean"))
        .sort_values(["scenario", "tpr", "fpr", "method", "sample_size"])
    )

    for scenario in sorted(aggregated["scenario"].unique()):
        scenario_frame = aggregated[aggregated["scenario"] == scenario]
        channels = (
            scenario_frame[["tpr", "fpr", "separation"]]
            .drop_duplicates()
            .sort_values(["separation", "tpr", "fpr"], ascending=[False, False, True])
        )
        for channel in channels.itertuples(index=False):
            frame = scenario_frame[scenario_frame["tpr"].eq(channel.tpr) & scenario_frame["fpr"].eq(channel.fpr)]
            fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
            metric_specs = [
                ("MAE", "MAE"),
                ("CI_SIZE", "CI size"),
                ("coverage_abs_gap", "abs. coverage gap"),
            ]
            for (metric, label), ax in zip(metric_specs, axes, strict=True):
                for method in METHODS:
                    group = frame[frame["method"] == method].sort_values("sample_size")
                    if group.empty or group[metric].isna().all():
                        continue
                    spec = METHOD_SPECS[method]
                    ax.plot(
                        group["sample_size"],
                        group[metric],
                        linewidth=2.2,
                        color=spec["color"],
                        label=spec["label"],
                    )
                ax.set_xscale("log")
                ax.set_xlabel("test sample size")
                ax.set_ylabel(label)
            axes[0].legend(loc="best", frameon=False)
            fig.suptitle(f"{SCENARIO_LABELS.get(scenario, scenario)} | TPR={channel.tpr:.2f}, FPR={channel.fpr:.2f}")
            fig.tight_layout()
            path = out_dir / f"sample_size_curve__{scenario}__tpr{channel.tpr:.2f}__fpr{channel.fpr:.2f}.pdf"
            _save_pdf(fig, path)
            plt.close(fig)
            paths.append(path)
    return paths


PLOT_KINDS = ("difference_heatmaps", "prevalence_sweeps", "size_curves")


def plot_results(summary: pd.DataFrame, out_dir: Path, plot_kinds: tuple[str, ...] = PLOT_KINDS) -> list[Path]:
    plot_dir = out_dir / "plots"
    paths: list[Path] = []
    if "difference_heatmaps" in plot_kinds:
        paths.extend(plot_difference_heatmaps(summary, plot_dir / "difference_heatmaps"))
    if "prevalence_sweeps" in plot_kinds:
        paths.extend(plot_prevalence_sweeps(summary, plot_dir / "prevalence_sweeps"))
    if "size_curves" in plot_kinds:
        paths.extend(plot_size_curves(summary, plot_dir / "size_curves"))
    return paths


def write_outputs(
    results: pd.DataFrame,
    out_dir: Path,
    plot_kinds: tuple[str, ...] = PLOT_KINDS,
) -> tuple[Path, Path, list[Path]]:
    raw_dir = out_dir / "raw"
    summary_dir = out_dir / "summary"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / "finite_sample_focus_results.parquet"
    summary_path = summary_dir / "finite_sample_focus_summary.parquet"

    results = _ensure_prediction_metrics(results)
    _log("summarizing finite-sample focus results")
    summary = summarize_results(results)
    results.to_parquet(raw_path, index=False)
    summary.to_parquet(summary_path, index=False)
    plot_paths = plot_results(summary, out_dir, plot_kinds=plot_kinds)
    return raw_path, summary_path, plot_paths


def _parse_tpr_fpr_pairs(values: list[str] | None) -> tuple[tuple[float, float], ...] | None:
    if not values:
        return None
    pairs: list[tuple[float, float]] = []
    for value in values:
        try:
            tpr_text, fpr_text = value.split(",", maxsplit=1)
            pairs.append((float(tpr_text), float(fpr_text)))
        except ValueError as exc:
            raise ValueError(f"invalid --tpr-fpr-pairs entry {value!r}; expected TPR,FPR") from exc
    return tuple(pairs)


def _build_config(args: argparse.Namespace) -> FocusConfig:
    quick = bool(args.quick)
    tpr_fpr_pairs = _parse_tpr_fpr_pairs(args.tpr_fpr_pairs)
    return FocusConfig(
        scenarios=tuple(args.scenarios),
        tpr_fpr_pairs=tpr_fpr_pairs or tuple(QUICK_TPR_FPR_PAIRS if quick else DEFAULT_TPR_FPR_PAIRS),
        sample_sizes=tuple(args.sample_sizes or (QUICK_SAMPLE_SIZES if quick else DEFAULT_SAMPLE_SIZES)),
        calibration_size=int(args.calibration_size),
        prevalences=tuple(args.prevalences or (QUICK_PREVALENCES if quick else DEFAULT_PREVALENCES)),
        repeats=int(args.repeats if args.repeats is not None else (5 if quick else 30)),
        seed=int(args.seed),
        confidence_level=float(args.confidence_level),
        posterior_samples=int(args.posterior_samples),
        q_grid_size=int(args.q_grid_size),
        pushdown_beta_prior=float(args.pushdown_beta_prior),
        denominator_epsilon=float(args.denominator_epsilon),
        n_jobs=int(args.n_jobs),
        parallel_backend=args.parallel_backend,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Focused synthetic experiment for Bayesian CC vs finite-sample pushdown ACC"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/synthetic_finite_sample_focus"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help="Use a small grid suitable for smoke tests")
    parser.add_argument("--plot-only", action="store_true", help="Load raw parquet and regenerate summaries/plots")
    parser.add_argument(
        "--plot-kinds",
        nargs="*",
        choices=PLOT_KINDS,
        default=list(PLOT_KINDS),
        help="Plot groups to generate; use with --plot-only to regenerate only selected plot groups",
    )
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--posterior-samples", type=int, default=1024)
    parser.add_argument("--q-grid-size", type=int, default=1001)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--calibration-size", type=int, default=1000)
    parser.add_argument("--pushdown-beta-prior", type=float, default=0.5)
    parser.add_argument("--denominator-epsilon", type=float, default=1e-6)
    parser.add_argument("--n-jobs", type=int, default=1, help="Number of workers for focused synthetic evaluation")
    parser.add_argument(
        "--parallel-backend",
        choices=["process", "thread"],
        default="process",
        help="Parallel backend used when --n-jobs > 1",
    )
    parser.add_argument(
        "--scenarios",
        nargs="*",
        choices=sorted(SCENARIO_LABELS),
        default=list(DEFAULT_SCENARIOS),
        help="Scenarios to run",
    )
    parser.add_argument("--sample-sizes", nargs="*", type=int)
    parser.add_argument("--prevalences", nargs="*", type=float)
    parser.add_argument(
        "--tpr-fpr-pairs",
        nargs="*",
        help="Pairs formatted as TPR,FPR, e.g. --tpr-fpr-pairs 1,0 0.98,0.02",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    plot_kinds = tuple(args.plot_kinds)
    if args.plot_only:
        summary_path = out_dir / "summary" / "finite_sample_focus_summary.parquet"
        if summary_path.exists():
            _log(f"plot-only mode: loading summary from {summary_path}")
            summary = pd.read_parquet(summary_path)
        else:
            raw_path = out_dir / "raw" / "finite_sample_focus_results.parquet"
            if not raw_path.exists():
                raise FileNotFoundError(
                    f"cannot use --plot-only because neither summary nor raw results exist: {summary_path}, {raw_path}"
                )
            _log(f"plot-only mode: loading raw results from {raw_path}")
            results = pd.read_parquet(raw_path)
            results = _ensure_prediction_metrics(results)
            _log("summarizing finite-sample focus results")
            summary = summarize_results(results)
        plot_paths = plot_results(summary, out_dir, plot_kinds=plot_kinds)
        _log(f"wrote {len(plot_paths)} plots under: {out_dir / 'plots'}")
        return
    else:
        config = _build_config(args)
        results = run_focus_experiment(config)

    raw_path, summary_path, plot_paths = write_outputs(results, out_dir, plot_kinds=plot_kinds)
    _log(f"wrote raw results: {raw_path}")
    _log(f"wrote summary: {summary_path}")
    _log(f"wrote {len(plot_paths)} plots under: {out_dir / 'plots'}")


if __name__ == "__main__":
    main()
