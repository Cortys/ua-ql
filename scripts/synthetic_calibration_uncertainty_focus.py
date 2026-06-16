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
from scipy.special import logsumexp

from uaql.synthetic_experiment import SyntheticRunConfig, _ensure_prediction_metrics, _fit_and_evaluate_method


ScenarioName = Literal["fixed_finite_target", "random_finite_target", "random_population_target"]
ParallelBackend = Literal["process", "thread"]

BAYESIAN_CC = "bayesian_cc"
FS_ACC = "mean_finite_sample_pushdown_acc"
METHODS = [BAYESIAN_CC, FS_ACC]

BLUE = "#355FB3"
RED = "#B33535"
BLACK = "#000000"
GRAY = "#8F8F8F"

METHOD_SPECS = {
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
DEFAULT_SAMPLE_SIZES = [25, 250]
DEFAULT_CALIBRATION_SIZES = [5, 10, 20, 50, 100, 200, 1000]
DEFAULT_PREVALENCES = [0.00, 0.04, 0.08, 0.20, 0.50, 0.80, 0.92, 0.96, 1.00]

QUICK_TPR_FPR_PAIRS = [(1.00, 0.00), (0.90, 0.10), (0.70, 0.30)]
QUICK_SAMPLE_SIZES = [25]
QUICK_CALIBRATION_SIZES = [5, 20, 1000]
QUICK_PREVALENCES = [0.04, 0.50, 0.96]

# BayesianCC uses uniform Beta(1, 1) calibration priors internally.
BAYESIAN_CC_BETA_PRIOR = 1.0


@dataclass(frozen=True)
class CalibrationFocusConfig:
    scenarios: tuple[ScenarioName, ...]
    tpr_fpr_pairs: tuple[tuple[float, float], ...]
    sample_sizes: tuple[int, ...]
    calibration_sizes: tuple[int, ...]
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


def _validate_config(config: CalibrationFocusConfig) -> None:
    if not config.scenarios:
        raise ValueError("at least one scenario is required")
    if config.repeats <= 0:
        raise ValueError("repeats must be positive")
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
    for calibration_size in config.calibration_sizes:
        if calibration_size <= 0:
            raise ValueError("calibration sizes must be positive")
    for prevalence in config.prevalences:
        _validate_probability("prevalence", prevalence)
    for tpr, fpr in config.tpr_fpr_pairs:
        _validate_probability("tpr", tpr)
        _validate_probability("fpr", fpr)
        if tpr <= fpr:
            raise ValueError(f"expected tpr > fpr, got tpr={tpr}, fpr={fpr}")


def _synthetic_run_config(config: CalibrationFocusConfig) -> SyntheticRunConfig:
    return SyntheticRunConfig(
        protocols=("fixed_prevalence",),
        tpr_fpr_pairs=config.tpr_fpr_pairs,
        sample_sizes=config.sample_sizes,
        calibration_sizes=config.calibration_sizes,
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


def _feedback_seed(task_seed: int) -> int:
    return int((task_seed + 7_919_119) % (2**32))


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


def _beta_mean(alpha: float, beta: float) -> float:
    return float(alpha / (alpha + beta))


def _beta_sd(alpha: float, beta: float) -> float:
    denominator = (alpha + beta) ** 2 * (alpha + beta + 1.0)
    return float(np.sqrt(alpha * beta / denominator))


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(weights * values))


def _weighted_sd(values: np.ndarray, weights: np.ndarray, mean: float) -> float:
    return float(np.sqrt(np.sum(weights * (values - mean) ** 2)))


def _calibration_diagnostics(
    tp_cal: int,
    fp_cal: int,
    calibration_size: int,
    tpr: float,
    fpr: float,
) -> dict[str, float | int]:
    prior = BAYESIAN_CC_BETA_PRIOR
    tpr_alpha = tp_cal + prior
    tpr_beta = calibration_size - tp_cal + prior
    fpr_alpha = fp_cal + prior
    fpr_beta = calibration_size - fp_cal + prior
    tpr_mean = _beta_mean(tpr_alpha, tpr_beta)
    fpr_mean = _beta_mean(fpr_alpha, fpr_beta)
    tpr_sd = _beta_sd(tpr_alpha, tpr_beta)
    fpr_sd = _beta_sd(fpr_alpha, fpr_beta)

    tpr_hat = tp_cal / calibration_size
    fpr_hat = fp_cal / calibration_size
    observed_separation = tpr_hat - fpr_hat
    true_separation = tpr - fpr
    return {
        "bayesian_cc_beta_prior": float(BAYESIAN_CC_BETA_PRIOR),
        "tpr_cal_hat": float(tpr_hat),
        "fpr_cal_hat": float(fpr_hat),
        "observed_separation": float(observed_separation),
        "tpr_cal_error": float(tpr_hat - tpr),
        "fpr_cal_error": float(fpr_hat - fpr),
        "separation_cal_error": float(observed_separation - true_separation),
        "tpr_post_mean_error": float(tpr_mean - tpr),
        "fpr_post_mean_error": float(fpr_mean - fpr),
        "separation_post_mean_error": float((tpr_mean - fpr_mean) - true_separation),
        "tpr_post_mean": float(tpr_mean),
        "fpr_post_mean": float(fpr_mean),
        "separation_post_mean": float(tpr_mean - fpr_mean),
        "tpr_post_sd": float(tpr_sd),
        "fpr_post_sd": float(fpr_sd),
        "separation_post_sd": float(np.sqrt(tpr_sd**2 + fpr_sd**2)),
        "calibration_uncertainty_norm": float(np.sqrt(tpr_sd**2 + fpr_sd**2)),
        "zero_fn_cal": int(tp_cal == calibration_size),
        "zero_fp_cal": int(fp_cal == 0),
        "nonpositive_observed_separation": int(tpr_hat <= fpr_hat),
    }


def _target_feedback_diagnostics(
    *,
    tp_cal: int,
    fp_cal: int,
    calibration_size: int,
    predicted_positive_count: int,
    sample_size: int,
    posterior_samples: int,
    q_grid_size: int,
    seed: int,
) -> dict[str, float]:
    prior = BAYESIAN_CC_BETA_PRIOR
    tpr_alpha = tp_cal + prior
    tpr_beta = calibration_size - tp_cal + prior
    fpr_alpha = fp_cal + prior
    fpr_beta = calibration_size - fp_cal + prior

    rng = np.random.default_rng(seed)
    tpr_samples = rng.beta(tpr_alpha, tpr_beta, size=posterior_samples)
    fpr_samples = rng.beta(fpr_alpha, fpr_beta, size=posterior_samples)
    q_grid = np.linspace(0.0, 1.0, q_grid_size)
    k = int(predicted_positive_count)
    n = int(sample_size)

    log_weights = np.empty(posterior_samples, dtype=float)
    chunk_size = 2048
    for start in range(0, posterior_samples, chunk_size):
        stop = min(start + chunk_size, posterior_samples)
        tpr = tpr_samples[start:stop]
        fpr = fpr_samples[start:stop]
        theta = fpr[:, None] * (1.0 - q_grid[None, :]) + tpr[:, None] * q_grid[None, :]
        theta = np.clip(theta, 1e-12, 1.0 - 1e-12)
        log_likelihood = k * np.log(theta) + (n - k) * np.log1p(-theta)
        log_weights[start:stop] = logsumexp(log_likelihood, axis=1) - np.log(q_grid_size)

    log_norm = logsumexp(log_weights)
    if not np.isfinite(log_norm):
        return {
            "bcc_feedback_tpr_mean": float("nan"),
            "bcc_feedback_fpr_mean": float("nan"),
            "bcc_feedback_separation_mean": float("nan"),
            "bcc_feedback_tpr_shift": float("nan"),
            "bcc_feedback_fpr_shift": float("nan"),
            "bcc_feedback_separation_shift": float("nan"),
            "bcc_feedback_abs_separation_shift": float("nan"),
            "bcc_feedback_tpr_sd": float("nan"),
            "bcc_feedback_fpr_sd": float("nan"),
            "bcc_feedback_ess": float("nan"),
            "bcc_feedback_relative_ess": float("nan"),
        }

    weights = np.exp(log_weights - log_norm)
    calibration_tpr_mean = _beta_mean(tpr_alpha, tpr_beta)
    calibration_fpr_mean = _beta_mean(fpr_alpha, fpr_beta)
    feedback_tpr_mean = _weighted_mean(tpr_samples, weights)
    feedback_fpr_mean = _weighted_mean(fpr_samples, weights)
    feedback_separation_mean = feedback_tpr_mean - feedback_fpr_mean
    calibration_separation_mean = calibration_tpr_mean - calibration_fpr_mean
    ess = float(1.0 / np.sum(weights**2))

    return {
        "bcc_feedback_tpr_mean": float(feedback_tpr_mean),
        "bcc_feedback_fpr_mean": float(feedback_fpr_mean),
        "bcc_feedback_separation_mean": float(feedback_separation_mean),
        "bcc_feedback_tpr_shift": float(feedback_tpr_mean - calibration_tpr_mean),
        "bcc_feedback_fpr_shift": float(feedback_fpr_mean - calibration_fpr_mean),
        "bcc_feedback_separation_shift": float(feedback_separation_mean - calibration_separation_mean),
        "bcc_feedback_abs_separation_shift": float(abs(feedback_separation_mean - calibration_separation_mean)),
        "bcc_feedback_tpr_sd": _weighted_sd(tpr_samples, weights, feedback_tpr_mean),
        "bcc_feedback_fpr_sd": _weighted_sd(fpr_samples, weights, feedback_fpr_mean),
        "bcc_feedback_ess": ess,
        "bcc_feedback_relative_ess": float(ess / posterior_samples),
    }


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
    calibration_diagnostics = _calibration_diagnostics(tp_cal, fp_cal, calibration_size, tpr, fpr)
    feedback_diagnostics = _target_feedback_diagnostics(
        tp_cal=tp_cal,
        fp_cal=fp_cal,
        calibration_size=calibration_size,
        predicted_positive_count=predicted_positive_count,
        sample_size=sample_size,
        posterior_samples=method_config.posterior_samples,
        q_grid_size=method_config.q_grid_size,
        seed=_feedback_seed(task_seed),
    )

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
        "pushdown_beta_prior": float(method_config.pushdown_beta_prior),
        **calibration_diagnostics,
        **feedback_diagnostics,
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
    task_spec: tuple[ScenarioName, float, int, int, float, float, int, int],
    method_config: SyntheticRunConfig,
) -> list[dict[str, float | int | str]]:
    scenario, prevalence, sample_size, calibration_size, tpr, fpr, repeat, task_seed = task_spec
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


def _generate_task_specs(
    config: CalibrationFocusConfig,
) -> list[tuple[ScenarioName, float, int, int, float, float, int, int]]:
    specs = [
        (scenario, prevalence, sample_size, calibration_size, tpr, fpr, repeat)
        for scenario in config.scenarios
        for tpr, fpr in config.tpr_fpr_pairs
        for sample_size in config.sample_sizes
        for calibration_size in config.calibration_sizes
        for prevalence in config.prevalences
        for repeat in range(config.repeats)
    ]
    seed_sequence = np.random.SeedSequence(config.seed)
    task_seeds = seed_sequence.spawn(len(specs))
    return [
        (*spec, int(seed.generate_state(1, dtype=np.uint32)[0])) for spec, seed in zip(specs, task_seeds, strict=True)
    ]


def run_calibration_focus_experiment(config: CalibrationFocusConfig) -> pd.DataFrame:
    _validate_config(config)
    method_config = _synthetic_run_config(config)
    task_specs = _generate_task_specs(config)
    progress_step = max(1, min(100, len(task_specs) // 20 if len(task_specs) >= 20 else 1))
    _log(
        "starting calibration-uncertainty focus experiment: "
        f"scenarios={','.join(config.scenarios)}, channels={len(config.tpr_fpr_pairs)}, "
        f"sample_sizes={list(config.sample_sizes)}, calibration_sizes={list(config.calibration_sizes)}, "
        f"prevalences={len(config.prevalences)}, repeats={config.repeats}, tasks={len(task_specs)}, "
        f"methods={len(METHODS)}, n_jobs={config.n_jobs}, backend={config.parallel_backend}"
    )

    rows: list[dict[str, float | int | str]] = []
    if config.n_jobs == 1:
        for index, task_spec in enumerate(task_specs, start=1):
            rows.extend(_evaluate_task_spec(task_spec, method_config))
            if index == len(task_specs) or index % progress_step == 0:
                _log(f"completed {index}/{len(task_specs)} calibration-focus tasks")
    else:
        executor_cls = ProcessPoolExecutor if config.parallel_backend == "process" else ThreadPoolExecutor
        completed = 0
        with executor_cls(max_workers=config.n_jobs) as executor:
            futures = [executor.submit(_evaluate_task_spec, task_spec, method_config) for task_spec in task_specs]
            for future in as_completed(futures):
                rows.extend(future.result())
                completed += 1
                if completed == len(task_specs) or completed % progress_step == 0:
                    _log(f"completed {completed}/{len(task_specs)} calibration-focus tasks")

    results = pd.DataFrame(rows).sort_values(
        [
            "scenario",
            "tpr",
            "fpr",
            "sample_size",
            "calibration_size",
            "requested_prevalence",
            "repeat",
            "method",
        ],
        ignore_index=True,
    )
    _log(f"completed calibration-uncertainty focus experiment: {len(results)} rows")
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
        "pushdown_beta_prior",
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
            mean_tpr_cal_hat=("tpr_cal_hat", "mean"),
            mean_fpr_cal_hat=("fpr_cal_hat", "mean"),
            mean_observed_separation=("observed_separation", "mean"),
            mean_tpr_cal_error=("tpr_cal_error", "mean"),
            mean_fpr_cal_error=("fpr_cal_error", "mean"),
            mean_separation_cal_error=("separation_cal_error", "mean"),
            mean_tpr_post_mean=("tpr_post_mean", "mean"),
            mean_fpr_post_mean=("fpr_post_mean", "mean"),
            mean_separation_post_mean=("separation_post_mean", "mean"),
            mean_tpr_post_mean_error=("tpr_post_mean_error", "mean"),
            mean_fpr_post_mean_error=("fpr_post_mean_error", "mean"),
            mean_separation_post_mean_error=("separation_post_mean_error", "mean"),
            mean_tpr_post_sd=("tpr_post_sd", "mean"),
            mean_fpr_post_sd=("fpr_post_sd", "mean"),
            mean_separation_post_sd=("separation_post_sd", "mean"),
            mean_calibration_uncertainty_norm=("calibration_uncertainty_norm", "mean"),
            zero_fn_cal_rate=("zero_fn_cal", "mean"),
            zero_fp_cal_rate=("zero_fp_cal", "mean"),
            nonpositive_observed_separation_rate=("nonpositive_observed_separation", "mean"),
            bcc_feedback_tpr_shift=("bcc_feedback_tpr_shift", "mean"),
            bcc_feedback_fpr_shift=("bcc_feedback_fpr_shift", "mean"),
            bcc_feedback_separation_shift=("bcc_feedback_separation_shift", "mean"),
            bcc_feedback_abs_separation_shift=("bcc_feedback_abs_separation_shift", "mean"),
            bcc_feedback_tpr_sd=("bcc_feedback_tpr_sd", "mean"),
            bcc_feedback_fpr_sd=("bcc_feedback_fpr_sd", "mean"),
            bcc_feedback_ess=("bcc_feedback_ess", "mean"),
            bcc_feedback_relative_ess=("bcc_feedback_relative_ess", "mean"),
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


def _channels_for_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame[["tpr", "fpr", "separation"]]
        .drop_duplicates()
        .sort_values(["separation", "tpr", "fpr"], ascending=[False, False, True])
    )


def _relative_luminance(color: tuple[float, float, float, float]) -> float:
    channels = []
    for value in color[:3]:
        channels.append(value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _draw_heatmap(
    values: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    *,
    cmap,
    norm: Normalize,
    value_format: str = ".3f",
) -> Path:
    fig, ax = plt.subplots(figsize=(1.05 * len(col_labels) + 2.8, 0.55 * len(row_labels) + 1.9))
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for row_idx in range(values.shape[0]):
        for col_idx in range(values.shape[1]):
            value = values[row_idx, col_idx]
            if np.isfinite(value):
                text_color = "white" if _relative_luminance(cmap(norm(value))) < 0.35 else "black"
                ax.text(
                    col_idx,
                    row_idx,
                    f"{value:{value_format}}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color=text_color,
                )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    _save_pdf(fig, output_path)
    plt.close(fig)
    return output_path


def _finite_symmetric_limit(values: np.ndarray) -> float:
    finite_values = values[np.isfinite(values)]
    limit = float(np.max(np.abs(finite_values))) if finite_values.size else 1.0
    return max(limit, 1e-9)


def _finite_range(values: np.ndarray) -> tuple[float, float]:
    finite_values = values[np.isfinite(values)]
    if not finite_values.size:
        return 0.0, 1.0
    low = float(np.min(finite_values))
    high = float(np.max(finite_values))
    if np.isclose(low, high):
        pad = max(abs(low) * 0.05, 1e-9)
        return low - pad, high + pad
    return low, high


def _aggregate_for_heatmaps(summary: pd.DataFrame) -> pd.DataFrame:
    frame = summary.copy()
    non_extreme_prevalence = frame["requested_prevalence"].between(0.0, 1.0, inclusive="neither")
    frame["MRAE_non_extreme"] = frame["MRAE"].where(non_extreme_prevalence)
    return (
        frame
        .groupby(["scenario", "method", "sample_size", "calibration_size", "tpr", "fpr", "separation"], as_index=False)
        .agg(
            MAE=("MAE", "mean"),
            MRAE=("MRAE_non_extreme", "mean"),
            KLD=("KLD", "mean"),
            CI_SIZE=("CI_SIZE", "mean"),
            coverage_abs_gap=("coverage_abs_gap", "mean"),
            bcc_feedback_abs_separation_shift=("bcc_feedback_abs_separation_shift", "mean"),
            bcc_feedback_relative_ess=("bcc_feedback_relative_ess", "mean"),
            mean_calibration_uncertainty_norm=("mean_calibration_uncertainty_norm", "mean"),
        )
        .sort_values(["scenario", "sample_size", "calibration_size", "separation", "tpr", "fpr", "method"])
    )


def plot_difference_heatmaps(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    _setup_plot_style()
    _log("generating calibration-size difference heatmaps")
    paths: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = _aggregate_for_heatmaps(summary)
    metrics = {
        "MAE": "MAE",
        "MRAE": "MRAE (excluding p=0/1)",
        "KLD": "KLD",
        "CI_SIZE": "CI size",
        "coverage_abs_gap": "absolute coverage gap",
    }

    for scenario in sorted(agg["scenario"].unique()):
        scenario_frame = agg[agg["scenario"] == scenario]
        for sample_size in sorted(scenario_frame["sample_size"].unique()):
            frame = scenario_frame[scenario_frame["sample_size"] == sample_size]
            index_cols = ["calibration_size", "tpr", "fpr", "separation"]
            bayes = frame[frame["method"] == BAYESIAN_CC].set_index(index_cols)
            fs = frame[frame["method"] == FS_ACC].set_index(index_cols)
            common_index = bayes.index.intersection(fs.index)
            if common_index.empty:
                continue

            channels = _channels_for_frame(frame)
            channel_labels = [_channel_label(float(row.tpr), float(row.fpr)) for row in channels.itertuples()]
            calibration_sizes = sorted(frame["calibration_size"].unique())
            col_labels = [str(int(size)) for size in calibration_sizes]
            cmap = LinearSegmentedColormap.from_list(
                "fs_bayes_calibration_advantage",
                [to_rgb(BLUE), (1.0, 1.0, 1.0), to_rgb(RED)],
            )

            for metric, metric_label in metrics.items():
                diff = (fs.loc[common_index, metric] - bayes.loc[common_index, metric]).reset_index(name="diff")
                diff["channel_label"] = [_channel_label(float(row.tpr), float(row.fpr)) for row in diff.itertuples()]
                pivot = diff.pivot(index="channel_label", columns="calibration_size", values="diff")
                pivot = pivot.reindex(index=channel_labels, columns=calibration_sizes)
                values = pivot.to_numpy(dtype=float)
                limit = _finite_symmetric_limit(values)
                title = (
                    f"FS-UP-ACC minus Bayesian CC: {metric_label}\n"
                    f"{SCENARIO_LABELS.get(scenario, scenario)}; m={int(sample_size)}; negative favors FS-UP-ACC"
                )
                path = out_dir / f"heatmap_diff_{metric}__{scenario}__m{int(sample_size)}.pdf"
                paths.append(
                    _draw_heatmap(
                        values,
                        channel_labels,
                        col_labels,
                        title,
                        "calibration size per class",
                        "TPR/FPR",
                        path,
                        cmap=cmap,
                        norm=Normalize(vmin=-limit, vmax=limit),
                    )
                )
    return paths


def plot_feedback_heatmaps(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    _setup_plot_style()
    _log("generating calibration feedback heatmaps")
    paths: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = _aggregate_for_heatmaps(summary)
    feedback = agg[agg["method"] == BAYESIAN_CC]
    metrics = {
        "mean_calibration_uncertainty_norm": "Calibration posterior SD norm",
        "bcc_feedback_abs_separation_shift": "Abs. Bayesian target-feedback shift in TPR-FPR",
        "bcc_feedback_relative_ess": "Bayesian target-feedback ESS / draws",
    }

    for scenario in sorted(feedback["scenario"].unique()):
        scenario_frame = feedback[feedback["scenario"] == scenario]
        for sample_size in sorted(scenario_frame["sample_size"].unique()):
            frame = scenario_frame[scenario_frame["sample_size"] == sample_size]
            channels = _channels_for_frame(frame)
            channel_labels = [_channel_label(float(row.tpr), float(row.fpr)) for row in channels.itertuples()]
            calibration_sizes = sorted(frame["calibration_size"].unique())
            col_labels = [str(int(size)) for size in calibration_sizes]
            for metric, metric_label in metrics.items():
                metric_frame = frame.copy()
                metric_frame["channel_label"] = [
                    _channel_label(float(row.tpr), float(row.fpr)) for row in metric_frame.itertuples()
                ]
                pivot = metric_frame.pivot(index="channel_label", columns="calibration_size", values=metric)
                pivot = pivot.reindex(index=channel_labels, columns=calibration_sizes)
                values = pivot.to_numpy(dtype=float)
                low, high = _finite_range(values)
                title = f"{metric_label}\n{SCENARIO_LABELS.get(scenario, scenario)}; m={int(sample_size)}"
                path = out_dir / f"heatmap_{metric}__{scenario}__m{int(sample_size)}.pdf"
                paths.append(
                    _draw_heatmap(
                        values,
                        channel_labels,
                        col_labels,
                        title,
                        "calibration size per class",
                        "TPR/FPR",
                        path,
                        cmap=plt.get_cmap("viridis"),
                        norm=Normalize(vmin=low, vmax=high),
                    )
                )
    return paths


def plot_calibration_curves(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    _setup_plot_style()
    _log("generating calibration-size curve plots")
    paths: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = _aggregate_for_heatmaps(summary)
    metric_specs = [
        ("MAE", "MAE"),
        ("KLD", "KLD"),
        ("CI_SIZE", "CI size"),
        ("coverage_abs_gap", "abs. coverage gap"),
    ]

    for scenario in sorted(frame["scenario"].unique()):
        scenario_frame = frame[frame["scenario"] == scenario]
        for sample_size in sorted(scenario_frame["sample_size"].unique()):
            size_frame = scenario_frame[scenario_frame["sample_size"] == sample_size]
            channels = _channels_for_frame(size_frame)
            for channel in channels.itertuples(index=False):
                plot_frame = size_frame[size_frame["tpr"].eq(channel.tpr) & size_frame["fpr"].eq(channel.fpr)]
                fig, axes = plt.subplots(1, 4, figsize=(14.2, 3.6))
                for (metric, label), ax in zip(metric_specs, axes, strict=True):
                    for method in METHODS:
                        group = plot_frame[plot_frame["method"] == method].sort_values("calibration_size")
                        if group.empty or group[metric].isna().all():
                            continue
                        spec = METHOD_SPECS[method]
                        ax.plot(
                            group["calibration_size"],
                            group[metric],
                            linewidth=2.2,
                            marker="o",
                            markersize=3.2,
                            color=spec["color"],
                            label=spec["label"],
                        )
                    ax.set_xscale("log")
                    ax.set_xlabel("calibration size per class")
                    ax.set_ylabel(label)
                axes[0].legend(loc="best", frameon=False)
                fig.suptitle(
                    f"{SCENARIO_LABELS.get(scenario, scenario)} | m={int(sample_size)}, "
                    f"TPR={channel.tpr:.2f}, FPR={channel.fpr:.2f}"
                )
                fig.tight_layout()
                path = (
                    out_dir
                    / f"calibration_curve__{scenario}__m{int(sample_size)}__tpr{channel.tpr:.2f}__fpr{channel.fpr:.2f}.pdf"
                )
                _save_pdf(fig, path)
                plt.close(fig)
                paths.append(path)
    return paths


def _landmark_calibration_sizes(calibration_sizes: list[int]) -> list[int]:
    if not calibration_sizes:
        return []
    landmarks = {min(calibration_sizes), max(calibration_sizes)}
    nearest_twenty = min(calibration_sizes, key=lambda value: abs(value - 20))
    landmarks.add(nearest_twenty)
    return sorted(landmarks)


def plot_prevalence_sweeps(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    _setup_plot_style()
    _log("generating calibration-focused prevalence sweep plots")
    paths: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    landmark_sizes = _landmark_calibration_sizes(sorted(int(size) for size in summary["calibration_size"].unique()))
    plot_summary = summary[summary["calibration_size"].isin(landmark_sizes)]

    setting_cols = ["scenario", "sample_size", "calibration_size", "tpr", "fpr"]
    settings = plot_summary[setting_cols].drop_duplicates().sort_values(setting_cols)
    for setting in settings.itertuples(index=False):
        frame = plot_summary[
            plot_summary["scenario"].eq(setting.scenario)
            & plot_summary["sample_size"].eq(setting.sample_size)
            & plot_summary["calibration_size"].eq(setting.calibration_size)
            & plot_summary["tpr"].eq(setting.tpr)
            & plot_summary["fpr"].eq(setting.fpr)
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
            f"m={int(setting.sample_size)}, n_cal={int(setting.calibration_size)}, "
            f"TPR={setting.tpr:.2f}, FPR={setting.fpr:.2f}"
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
        for method in METHODS:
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
            f"__ncal{int(setting.calibration_size)}__tpr{setting.tpr:.2f}__fpr{setting.fpr:.2f}.pdf"
        )
        _save_pdf(fig, path)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_results(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    plot_dir = out_dir / "plots"
    paths: list[Path] = []
    paths.extend(plot_difference_heatmaps(summary, plot_dir / "calibration_difference_heatmaps"))
    paths.extend(plot_feedback_heatmaps(summary, plot_dir / "feedback_heatmaps"))
    paths.extend(plot_calibration_curves(summary, plot_dir / "calibration_curves"))
    paths.extend(plot_prevalence_sweeps(summary, plot_dir / "prevalence_sweeps"))
    return paths


def write_outputs(results: pd.DataFrame, out_dir: Path) -> tuple[Path, Path, list[Path]]:
    raw_dir = out_dir / "raw"
    summary_dir = out_dir / "summary"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / "calibration_uncertainty_focus_results.parquet"
    summary_path = summary_dir / "calibration_uncertainty_focus_summary.parquet"

    results = _ensure_prediction_metrics(results)
    _log("summarizing calibration-uncertainty focus results")
    summary = summarize_results(results)
    results.to_parquet(raw_path, index=False)
    summary.to_parquet(summary_path, index=False)
    plot_paths = plot_results(summary, out_dir)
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


def _build_config(args: argparse.Namespace) -> CalibrationFocusConfig:
    quick = bool(args.quick)
    tpr_fpr_pairs = _parse_tpr_fpr_pairs(args.tpr_fpr_pairs)
    return CalibrationFocusConfig(
        scenarios=tuple(args.scenarios),
        tpr_fpr_pairs=tpr_fpr_pairs or tuple(QUICK_TPR_FPR_PAIRS if quick else DEFAULT_TPR_FPR_PAIRS),
        sample_sizes=tuple(args.sample_sizes or (QUICK_SAMPLE_SIZES if quick else DEFAULT_SAMPLE_SIZES)),
        calibration_sizes=tuple(args.calibration_sizes or (QUICK_CALIBRATION_SIZES if quick else DEFAULT_CALIBRATION_SIZES)),
        prevalences=tuple(args.prevalences or (QUICK_PREVALENCES if quick else DEFAULT_PREVALENCES)),
        repeats=int(args.repeats if args.repeats is not None else (3 if quick else 30)),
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
        description="Focused synthetic experiment for Bayesian CC vs FS-UP-ACC under calibration uncertainty"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/synthetic_calibration_uncertainty_focus"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help="Use a small grid suitable for smoke tests")
    parser.add_argument("--plot-only", action="store_true", help="Load raw parquet and regenerate summaries/plots")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--posterior-samples", type=int, default=1024)
    parser.add_argument("--q-grid-size", type=int, default=1001)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument(
        "--pushdown-beta-prior",
        type=float,
        default=1.0,
        help="Beta prior for FS-UP-ACC; default 1.0 matches Bayesian CC's uniform calibration prior",
    )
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
    parser.add_argument("--calibration-sizes", nargs="*", type=int)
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
    if args.plot_only:
        raw_path = out_dir / "raw" / "calibration_uncertainty_focus_results.parquet"
        if not raw_path.exists():
            raise FileNotFoundError(f"cannot use --plot-only because raw results are missing: {raw_path}")
        _log(f"plot-only mode: loading raw results from {raw_path}")
        results = pd.read_parquet(raw_path)
    else:
        config = _build_config(args)
        if config.pushdown_beta_prior != BAYESIAN_CC_BETA_PRIOR:
            _log(
                "warning: Bayesian CC uses a fixed Beta(1, 1) calibration prior; "
                f"FS-UP-ACC is using beta_prior={config.pushdown_beta_prior:g}"
            )
        results = run_calibration_focus_experiment(config)

    raw_path, summary_path, plot_paths = write_outputs(results, out_dir)
    _log(f"wrote raw results: {raw_path}")
    _log(f"wrote summary: {summary_path}")
    _log(f"wrote {len(plot_paths)} plots under: {out_dir / 'plots'}")


if __name__ == "__main__":
    main()
