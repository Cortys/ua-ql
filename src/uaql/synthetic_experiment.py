from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from quapy.method import aggregative, confidence
from quapy.method.confidence import WithConfidenceABC


ProtocolName = Literal["fixed_prevalence", "random_composition"]
ParallelBackend = Literal["process", "thread"]

METHODS = [
    "cc",
    "acc",
    # "pushdown_acc",
    # "discrete_pushdown_acc",
    "mean_finite_sample_pushdown_acc",
    "bayesian_cc",
]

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

DEFAULT_TPR_FPR_PAIRS = [
    (0.90, 0.10),
    (0.80, 0.20),
    (0.70, 0.30),
    (0.65, 0.25),
    (0.60, 0.40),
]
DEFAULT_SAMPLE_SIZES = [25, 50, 100, 250]
DEFAULT_CALIBRATION_SIZES = [20, 50, 200]
DEFAULT_PREVALENCES = [round(float(x), 2) for x in np.linspace(0.05, 0.95, 19)]

QUICK_TPR_FPR_PAIRS = [(0.90, 0.10), (0.70, 0.30), (0.60, 0.40)]
QUICK_SAMPLE_SIZES = [25, 100]
QUICK_CALIBRATION_SIZES = [20, 200]
QUICK_PREVALENCES = [0.10, 0.30, 0.50, 0.70, 0.90]


def _log(message: str) -> None:
    print(message, flush=True)


@dataclass(frozen=True)
class SyntheticRunConfig:
    protocols: tuple[ProtocolName, ...]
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


@dataclass(frozen=True)
class SyntheticTask:
    protocol: ProtocolName
    tpr: float
    fpr: float
    sample_size: int
    calibration_size: int
    prevalence: float
    repeat: int
    seed: int


class PredictionColumnClassifier(BaseEstimator):
    """Classifier that returns the precomputed prediction stored in X[:, 0]."""

    def fit(self, X, y):
        self.classes_ = np.asarray(sorted(np.unique(y)))
        return self

    def predict(self, X):
        X_arr = np.asarray(X)
        predictions = X_arr if X_arr.ndim == 1 else X_arr[:, 0]
        return predictions.astype(int)

    def predict_proba(self, X):
        predictions = self.predict(X)
        probabilities = np.zeros((len(predictions), len(self.classes_)), dtype=float)
        class_to_index = {int(label): index for index, label in enumerate(self.classes_)}
        for row, prediction in enumerate(predictions):
            probabilities[row, class_to_index[int(prediction)]] = 1.0
        return probabilities


def _validate_probability(name: str, value: float) -> None:
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")


def _validate_config(config: SyntheticRunConfig) -> None:
    if not config.protocols:
        raise ValueError("at least one protocol is required")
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

    for tpr, fpr in config.tpr_fpr_pairs:
        _validate_probability("tpr", tpr)
        _validate_probability("fpr", fpr)
        if tpr <= fpr:
            raise ValueError(f"expected tpr > fpr, got tpr={tpr}, fpr={fpr}")
    for sample_size in config.sample_sizes:
        if sample_size <= 0:
            raise ValueError("sample sizes must be positive")
    for calibration_size in config.calibration_sizes:
        if calibration_size <= 0:
            raise ValueError("calibration sizes must be positive")
    for prevalence in config.prevalences:
        _validate_probability("prevalence", prevalence)


def _metric_row(target: float, point: float, ci_low: float, ci_high: float) -> dict[str, float]:
    covered = float(ci_low <= target <= ci_high) if np.isfinite(ci_low) and np.isfinite(ci_high) else float("nan")
    finite_prediction = np.isfinite(target) and np.isfinite(point)
    return {
        "AE": float(abs(point - target)),
        "SE": float((point - target) ** 2),
        "bias": float(point - target),
        "RAE": float(abs(point - target) / max(abs(target), 1e-12)) if finite_prediction else float("nan"),
        "KLD": _binary_kld(target, point) if finite_prediction else float("nan"),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "CI_SIZE": float(ci_high - ci_low) if np.isfinite(ci_low) and np.isfinite(ci_high) else float("nan"),
        "COVERED": covered,
    }


def _binary_kld(target: float, point: float, epsilon: float = 1e-12) -> float:
    p = float(np.clip(target, epsilon, 1.0 - epsilon))
    q = float(np.clip(point, epsilon, 1.0 - epsilon))
    return float(p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q)))


def _ensure_prediction_metrics(results: pd.DataFrame) -> pd.DataFrame:
    missing_metrics = [metric for metric in ("RAE", "KLD") if metric not in results.columns]
    if not missing_metrics:
        return results

    if "target_prevalence" not in results.columns or "predicted_prevalence" not in results.columns:
        raise ValueError(f"cannot backfill missing metrics without target/predicted prevalence columns: {missing_metrics}")

    results = results.copy()
    target = pd.to_numeric(results["target_prevalence"], errors="coerce").to_numpy(dtype=float)
    predicted = pd.to_numeric(results["predicted_prevalence"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(target) & np.isfinite(predicted)

    if "RAE" in missing_metrics:
        rae = np.full(len(results), np.nan, dtype=float)
        rae[finite] = np.abs(predicted[finite] - target[finite]) / np.maximum(np.abs(target[finite]), 1e-12)
        results["RAE"] = rae
    if "KLD" in missing_metrics:
        kld = np.full(len(results), np.nan, dtype=float)
        p = np.clip(target[finite], 1e-12, 1.0 - 1e-12)
        q = np.clip(predicted[finite], 1e-12, 1.0 - 1e-12)
        kld[finite] = p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q))
        results["KLD"] = kld
    return results


def _bag_from_predictions(predictions: np.ndarray) -> np.ndarray:
    return np.asarray(predictions, dtype=int).reshape(-1, 1)


def _validation_bag(tp_cal: int, fp_cal: int, calibration_size: int) -> tuple[np.ndarray, np.ndarray]:
    fn_cal = calibration_size - tp_cal
    tn_cal = calibration_size - fp_cal
    y_val = np.asarray([1] * calibration_size + [0] * calibration_size, dtype=int)
    pred_val = np.asarray([1] * tp_cal + [0] * fn_cal + [1] * fp_cal + [0] * tn_cal, dtype=int)
    return _bag_from_predictions(pred_val), y_val


def _test_bag(predicted_positive_count: int, sample_size: int) -> np.ndarray:
    predictions = np.asarray([1] * predicted_positive_count + [0] * (sample_size - predicted_positive_count), dtype=int)
    return _bag_from_predictions(predictions)


def _make_quantifier(
    method: str,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: SyntheticRunConfig,
    posterior_seed: int,
):
    classifier = PredictionColumnClassifier()
    common = {"classifier": classifier, "fit_classifier": True, "val_split": (X_val, y_val)}

    if method == "cc":
        return aggregative.CC(classifier=classifier, fit_classifier=True)

    if method == "acc":
        return aggregative.ACC(**common, norm="clip")

    if method == "pushdown_acc":
        return confidence.PushdownACC(
            **common,
            beta_prior=config.pushdown_beta_prior,
            denominator_epsilon=config.denominator_epsilon,
            support_strategy="clip",
            summary="mean",
            num_posterior_samples=config.posterior_samples,
            posterior_seed=posterior_seed,
            sampling_backend="numpy",
            q_grid_size=config.q_grid_size,
            confidence_level=config.confidence_level,
            region="intervals",
        )

    if method == "discrete_pushdown_acc":
        return confidence.DiscretePushdownACC(
            **common,
            beta_prior=config.pushdown_beta_prior,
            denominator_epsilon=config.denominator_epsilon,
            support_strategy="clip",
            summary="mean",
            num_posterior_samples=config.posterior_samples,
            posterior_seed=posterior_seed,
            sampling_backend="numpy",
            q_grid_size=config.q_grid_size,
            confidence_level=config.confidence_level,
            region="intervals",
        )

    if method in {"finite_sample_pushdown_acc", "mean_finite_sample_pushdown_acc", "mode_finite_sample_pushdown_acc"}:
        summary = {
            "finite_sample_pushdown_acc": "rounded_mean",
            "mean_finite_sample_pushdown_acc": "mean",
            "mode_finite_sample_pushdown_acc": "mode",
        }[method]
        return confidence.FiniteSamplePushdownACC(
            **common,
            beta_prior=config.pushdown_beta_prior,
            denominator_epsilon=config.denominator_epsilon,
            support_strategy="clip",
            summary=summary,
            num_posterior_samples=config.posterior_samples,
            posterior_seed=posterior_seed,
            sampling_backend="numpy",
            q_grid_size=config.q_grid_size,
            confidence_level=config.confidence_level,
            region="intervals",
        )

    if method == "bayesian_cc":
        return confidence.BayesianCC(
            **common,
            backend="binary_grid",
            cache_posteriors=False,
            num_warmup=1,
            num_samples=config.posterior_samples,
            q_grid_size=config.q_grid_size,
            posterior_conditional_samples=config.posterior_samples,
            posterior_seed=posterior_seed,
            confidence_level=config.confidence_level,
            region="intervals",
        )

    raise ValueError(f"unsupported method {method!r}")


def _extract_interval(region) -> tuple[float, float]:
    if region is None:
        return float("nan"), float("nan")
    if hasattr(region, "I_low") and hasattr(region, "I_high"):
        return float(region.I_low[1]), float(region.I_high[1])
    return float("nan"), float("nan")


def _posterior_mass_true_count(quantifier, X_test: np.ndarray, true_positive_count: int, sample_size: int) -> float:
    if not hasattr(quantifier, "_discrete_prevalence_posterior"):
        return float("nan")
    grid, posterior_mass = quantifier._discrete_prevalence_posterior(quantifier.classify(X_test))
    if len(grid) == sample_size + 1:
        return float(posterior_mass[true_positive_count])
    return float("nan")


def _fit_and_evaluate_method(
    *,
    method: str,
    target: float,
    true_positive_count: int,
    predicted_positive_count: int,
    sample_size: int,
    tp_cal: int,
    fp_cal: int,
    calibration_size: int,
    config: SyntheticRunConfig,
    posterior_seed: int,
) -> dict[str, float | str | bool]:
    X_val, y_val = _validation_bag(tp_cal, fp_cal, calibration_size)
    X_test = _test_bag(predicted_positive_count, sample_size)
    X_train = np.asarray([[0], [1]], dtype=int)
    y_train = np.asarray([0, 1], dtype=int)

    quantifier = _make_quantifier(method, X_val, y_val, config, posterior_seed=posterior_seed)
    quantifier.fit(X_train, y_train)

    if isinstance(quantifier, WithConfidenceABC):
        prev, region = quantifier.quantify_conf(X_test, confidence_level=config.confidence_level)
        ci_low, ci_high = _extract_interval(region)
    else:
        prev = quantifier.quantify(X_test)
        ci_low = ci_high = float("nan")

    prev = np.asarray(prev, dtype=float)
    point = float(prev[1] / prev.sum()) if np.isfinite(prev).all() and prev.sum() > 0 else float("nan")
    posterior_mass = _posterior_mass_true_count(quantifier, X_test, true_positive_count, sample_size)
    metrics = _metric_row(target, point, ci_low, ci_high)
    return {
        "method": method,
        "predicted_prevalence": point,
        "posterior_mass_true_count": posterior_mass,
        **metrics,
    }


def _draw_observation(
    protocol: ProtocolName,
    prevalence: float,
    sample_size: int,
    tpr: float,
    fpr: float,
    rng: np.random.Generator,
) -> tuple[int, int, float, float]:
    if protocol == "fixed_prevalence":
        true_positive_count = int(np.clip(np.floor(prevalence * sample_size + 0.5), 0, sample_size))
        population_prevalence = true_positive_count / sample_size
    elif protocol == "random_composition":
        true_positive_count = int(rng.binomial(sample_size, prevalence))
        population_prevalence = prevalence
    else:
        raise ValueError(f"unsupported protocol {protocol!r}")

    predicted_from_positive = int(rng.binomial(true_positive_count, tpr))
    predicted_from_negative = int(rng.binomial(sample_size - true_positive_count, fpr))
    predicted_positive_count = predicted_from_positive + predicted_from_negative
    finite_prevalence = true_positive_count / sample_size
    return true_positive_count, predicted_positive_count, finite_prevalence, population_prevalence


def _target_for_protocol(protocol: ProtocolName, finite_prevalence: float, population_prevalence: float) -> float:
    if protocol == "fixed_prevalence":
        return finite_prevalence
    if protocol == "random_composition":
        return population_prevalence
    raise ValueError(f"unsupported protocol {protocol!r}")


def _generate_tasks(config: SyntheticRunConfig) -> list[SyntheticTask]:
    task_specs = [
        (protocol, tpr, fpr, sample_size, calibration_size, prevalence, repeat)
        for protocol in config.protocols
        for tpr, fpr in config.tpr_fpr_pairs
        for sample_size in config.sample_sizes
        for calibration_size in config.calibration_sizes
        for prevalence in config.prevalences
        for repeat in range(config.repeats)
    ]
    seed_sequence = np.random.SeedSequence(config.seed)
    task_seeds = seed_sequence.spawn(len(task_specs))
    return [
        SyntheticTask(
            protocol=protocol,
            tpr=tpr,
            fpr=fpr,
            sample_size=sample_size,
            calibration_size=calibration_size,
            prevalence=prevalence,
            repeat=repeat,
            seed=int(seed.generate_state(1, dtype=np.uint32)[0]),
        )
        for (protocol, tpr, fpr, sample_size, calibration_size, prevalence, repeat), seed in zip(
            task_specs, task_seeds, strict=True
        )
    ]


def _posterior_seed(task_seed: int, method_index: int) -> int:
    return int((task_seed + 1_000_003 * (method_index + 1)) % (2**32))


def _run_synthetic_task(task: SyntheticTask, config: SyntheticRunConfig) -> list[dict[str, float | int | str | bool]]:
    rng = np.random.default_rng(task.seed)
    true_positive_count, predicted_positive_count, finite_prevalence, population_prevalence = _draw_observation(
        task.protocol,
        task.prevalence,
        task.sample_size,
        task.tpr,
        task.fpr,
        rng,
    )
    tp_cal = int(rng.binomial(task.calibration_size, task.tpr))
    fp_cal = int(rng.binomial(task.calibration_size, task.fpr))
    target = _target_for_protocol(task.protocol, finite_prevalence, population_prevalence)

    base_row = {
        "protocol": task.protocol,
        "requested_prevalence": float(task.prevalence),
        "target_prevalence": float(target),
        "finite_prevalence": float(finite_prevalence),
        "population_prevalence": float(population_prevalence),
        "true_positive_count": int(true_positive_count),
        "predicted_positive_count": int(predicted_positive_count),
        "predicted_positive_prevalence": float(predicted_positive_count / task.sample_size),
        "sample_size": int(task.sample_size),
        "calibration_size": int(task.calibration_size),
        "tpr": float(task.tpr),
        "fpr": float(task.fpr),
        "separation": float(task.tpr - task.fpr),
        "tp_cal": int(tp_cal),
        "fn_cal": int(task.calibration_size - tp_cal),
        "fp_cal": int(fp_cal),
        "tn_cal": int(task.calibration_size - fp_cal),
        "repeat": int(task.repeat),
        "task_seed": int(task.seed),
    }

    rows: list[dict[str, float | int | str | bool]] = []
    for method_index, method in enumerate(METHODS):
        method_row = _fit_and_evaluate_method(
            method=method,
            target=target,
            true_positive_count=true_positive_count,
            predicted_positive_count=predicted_positive_count,
            sample_size=task.sample_size,
            tp_cal=tp_cal,
            fp_cal=fp_cal,
            calibration_size=task.calibration_size,
            config=config,
            posterior_seed=_posterior_seed(task.seed, method_index),
        )
        rows.append({**base_row, **method_row})
    return rows


def _log_serial_settings(config: SyntheticRunConfig) -> None:
    for protocol in config.protocols:
        _log(f"protocol: {protocol}")
        for tpr, fpr in config.tpr_fpr_pairs:
            for sample_size in config.sample_sizes:
                for calibration_size in config.calibration_sizes:
                    _log(
                        f"  setting: m={sample_size}, n_cal={calibration_size}, "
                        f"TPR={tpr:.2f}, FPR={fpr:.2f}"
                    )


def _run_tasks_serial(tasks: list[SyntheticTask], config: SyntheticRunConfig) -> list[dict[str, float | int | str | bool]]:
    _log_serial_settings(config)
    rows: list[dict[str, float | int | str | bool]] = []
    for task in tasks:
        rows.extend(_run_synthetic_task(task, config))
    return rows


def _run_tasks_parallel(tasks: list[SyntheticTask], config: SyntheticRunConfig) -> list[dict[str, float | int | str | bool]]:
    executor_cls = ProcessPoolExecutor if config.parallel_backend == "process" else ThreadPoolExecutor
    progress_step = max(1, min(100, len(tasks) // 20 if len(tasks) >= 20 else 1))
    rows: list[dict[str, float | int | str | bool]] = []
    completed = 0
    with executor_cls(max_workers=config.n_jobs) as executor:
        futures = [executor.submit(_run_synthetic_task, task, config) for task in tasks]
        for future in as_completed(futures):
            rows.extend(future.result())
            completed += 1
            if completed == len(tasks) or completed % progress_step == 0:
                _log(f"completed {completed}/{len(tasks)} synthetic tasks")
    return rows


def run_synthetic_experiment(config: SyntheticRunConfig) -> pd.DataFrame:
    _validate_config(config)
    tasks = _generate_tasks(config)

    _log(
        "starting synthetic evaluation: "
        f"protocols={','.join(config.protocols)}, "
        f"channels={len(config.tpr_fpr_pairs)}, "
        f"sample_sizes={list(config.sample_sizes)}, "
        f"calibration_sizes={list(config.calibration_sizes)}, "
        f"prevalences={len(config.prevalences)}, repeats={config.repeats}, "
        f"tasks={len(tasks)}, methods={len(METHODS)}, n_jobs={config.n_jobs}, backend={config.parallel_backend}"
    )

    if config.n_jobs == 1:
        rows = _run_tasks_serial(tasks, config)
    else:
        rows = _run_tasks_parallel(tasks, config)

    results = pd.DataFrame(rows).sort_values(
        [
            "protocol",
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
    _log(f"completed synthetic evaluation: {len(results)} rows")
    return results


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "protocol",
        "method",
        "requested_prevalence",
        "sample_size",
        "calibration_size",
        "tpr",
        "fpr",
        "separation",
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
            posterior_mass_true_count=("posterior_mass_true_count", "mean"),
        )
        .sort_values(group_cols)
    )
    summary["coverage_gap"] = summary["COVERED"] - 0.95
    return summary


def _method_colors() -> dict[str, str]:
    return {method: str(spec["color"]) for method, spec in METHOD_SPECS.items()}


def _method_label(method: str) -> str:
    spec = METHOD_SPECS.get(method)
    return str(spec["label"]) if spec is not None else method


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


def plot_prevalence_sweeps(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    _setup_plot_style()
    _log("generating prevalence sweep plots")
    paths: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    setting_cols = ["protocol", "sample_size", "calibration_size", "tpr", "fpr"]
    settings = summary[setting_cols].drop_duplicates().sort_values(setting_cols)
    for _, setting in settings.iterrows():
        mask = np.ones(len(summary), dtype=bool)
        for col in setting_cols:
            mask &= summary[col].eq(setting[col]).to_numpy()
        frame = summary[mask]
        fig, ax = plt.subplots(figsize=(5.8, 5.8))
        ax.plot([0.0, 1.0], [0.0, 1.0], linestyle=":", color=GRAY, linewidth=1.4, label="Ground truth", zorder=1)

        for method in METHODS:
            group = frame[frame["method"] == method].sort_values("mean_target_prevalence")
            if group.empty:
                continue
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
        ax.set_xlabel("True Prevalence")
        ax.set_ylabel("Predicted Prevalence")
        ax.set_title(
            f"{setting['protocol']} | m={int(setting['sample_size'])}, "
            f"n_cal={int(setting['calibration_size'])}, TPR={setting['tpr']:.2f}, FPR={setting['fpr']:.2f}"
        )
        ax.legend(loc="best", frameon=False)

        mae_by_method = frame.groupby("method")["MAE"].mean()
        coverage_by_method = frame.groupby("method")["COVERED"].mean()
        mae_y_positions = [0.04 + 0.055 * idx for idx in range(len(METHODS))]
        for method, y_pos in zip(METHODS, mae_y_positions, strict=True):
            spec = METHOD_SPECS[method]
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

        coverage_y_pos = mae_y_positions[-1] + 0.055
        for method in METHODS:
            spec = METHOD_SPECS[method]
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
                coverage_y_pos += 0.055

        fig.tight_layout()
        path = out_dir / (
            f"prevalence_sweep__{setting['protocol']}__m{int(setting['sample_size'])}"
            f"__ncal{int(setting['calibration_size'])}__tpr{setting['tpr']:.2f}__fpr{setting['fpr']:.2f}.pdf"
        )
        _save_pdf(fig, path)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_rate_sweeps(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    _setup_plot_style()
    _log("generating rate sweep plots")
    paths: list[Path] = []
    colors = _method_colors()
    out_dir.mkdir(parents=True, exist_ok=True)

    aggregated = (
        summary
        .groupby(["protocol", "method", "sample_size", "calibration_size", "tpr", "fpr", "separation"], as_index=False)
        .agg(MAE=("MAE", "mean"), COVERED=("COVERED", "mean"), CI_SIZE=("CI_SIZE", "mean"), bias=("bias", "mean"))
        .sort_values(["protocol", "sample_size", "calibration_size", "separation", "tpr", "fpr", "method"])
    )

    setting_cols = ["protocol", "sample_size", "calibration_size"]
    settings = aggregated[setting_cols].drop_duplicates().sort_values(setting_cols)
    for _, setting in settings.iterrows():
        frame = aggregated[
            aggregated["protocol"].eq(setting["protocol"])
            & aggregated["sample_size"].eq(setting["sample_size"])
            & aggregated["calibration_size"].eq(setting["calibration_size"])
        ]
        channels = (
            frame[["tpr", "fpr", "separation"]]
            .drop_duplicates()
            .sort_values(["separation", "tpr", "fpr"])
            .reset_index(drop=True)
        )
        channels["rate_index"] = np.arange(len(channels), dtype=int)
        plot_frame = frame.merge(channels, on=["tpr", "fpr", "separation"], how="left")
        tick_labels = [f"{row.tpr:.2f}/{row.fpr:.2f}\nΔ={row.separation:.2f}" for row in channels.itertuples()]

        for metric in ["MAE", "COVERED", "CI_SIZE"]:
            fig, ax = plt.subplots(figsize=(5.8, 4.0))
            for method in METHODS:
                group = plot_frame[plot_frame["method"] == method].sort_values("rate_index")
                if group.empty:
                    continue
                ax.plot(
                    group["rate_index"],
                    group[metric],
                    linewidth=2.2,
                    color=colors[method],
                    label=_method_label(method),
                )
            if metric == "COVERED":
                ax.axhline(0.95, linestyle=":", linewidth=1.4, color=GRAY, label="Nominal 0.95")
                ax.set_ylim(0.0, 1.02)
            ax.set_xticks(channels["rate_index"])
            ax.set_xticklabels(tick_labels)
            ax.set_xlabel("Prediction channel (TPR/FPR)")
            ax.set_ylabel(metric)
            ax.set_title(
                f"{metric} | {setting['protocol']} | "
                f"m={int(setting['sample_size'])}, n_cal={int(setting['calibration_size'])}"
            )
            ax.legend(frameon=False, loc="best")
            fig.tight_layout()
            path = (
                out_dir
                / f"rate_sweep_{metric}__{setting['protocol']}__m{int(setting['sample_size'])}__ncal{int(setting['calibration_size'])}.pdf"
            )
            _save_pdf(fig, path)
            plt.close(fig)
            paths.append(path)
    return paths


def plot_size_curves(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    _setup_plot_style()
    _log("generating size curve plots")
    paths: list[Path] = []
    colors = _method_colors()
    out_dir.mkdir(parents=True, exist_ok=True)

    aggregated = (
        summary
        .groupby(["protocol", "method", "sample_size", "calibration_size"], as_index=False)
        .agg(MAE=("MAE", "mean"), COVERED=("COVERED", "mean"), CI_SIZE=("CI_SIZE", "mean"), bias=("bias", "mean"))
        .sort_values(["protocol", "method", "sample_size", "calibration_size"])
    )

    for protocol in sorted(aggregated["protocol"].unique()):
        frame = aggregated[aggregated["protocol"] == protocol]
        for x_col, fixed_col, prefix in [
            ("calibration_size", "sample_size", "calibration_curve"),
            ("sample_size", "calibration_size", "sample_size_curve"),
        ]:
            for fixed_value in sorted(frame[fixed_col].unique()):
                plot_frame = frame[frame[fixed_col] == fixed_value]
                fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
                for metric, ax in zip(["MAE", "COVERED", "CI_SIZE"], axes, strict=True):
                    for method in METHODS:
                        group = plot_frame[plot_frame["method"] == method].sort_values(x_col)
                        if group.empty:
                            continue
                        ax.plot(
                            group[x_col],
                            group[metric],
                            linewidth=2.2,
                            color=colors[method],
                            label=_method_label(method),
                        )
                    if metric == "COVERED":
                        ax.axhline(0.95, linestyle=":", linewidth=1.4, color=GRAY)
                    ax.set_xscale("log")
                    ax.set_xlabel(x_col)
                    ax.set_ylabel(metric)
                axes[0].legend(loc="best", frameon=False)
                fig.suptitle(f"{protocol} | fixed {fixed_col}={int(fixed_value)}")
                fig.tight_layout()
                path = out_dir / f"{prefix}__{protocol}__{fixed_col}{int(fixed_value)}.pdf"
                _save_pdf(fig, path)
                plt.close(fig)
                paths.append(path)
    return paths


def plot_results(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    plot_dir = out_dir / "plots"
    paths: list[Path] = []
    paths.extend(plot_prevalence_sweeps(summary, plot_dir / "prevalence_sweeps"))
    paths.extend(plot_rate_sweeps(summary, plot_dir / "rate_sweeps"))
    paths.extend(plot_size_curves(summary, plot_dir / "size_curves"))
    return paths


def write_outputs(results: pd.DataFrame, out_dir: Path) -> tuple[Path, Path, list[Path]]:
    raw_dir = out_dir / "raw"
    summary_dir = out_dir / "summary"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / "synthetic_results.parquet"
    summary_path = summary_dir / "synthetic_summary.parquet"

    results = _ensure_prediction_metrics(results)
    _log("summarizing synthetic results")
    summary = summarize_results(results)
    results.to_parquet(raw_path, index=False)
    summary.to_parquet(summary_path, index=False)
    plot_paths = plot_results(summary, out_dir)
    return raw_path, summary_path, plot_paths


def _parse_protocol(value: str) -> tuple[ProtocolName, ...]:
    if value == "all":
        return ("fixed_prevalence", "random_composition")
    if value == "fixed-prevalence":
        return ("fixed_prevalence",)
    if value == "random-composition":
        return ("random_composition",)
    raise ValueError(f"unsupported protocol {value!r}")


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


def _build_config(args: argparse.Namespace) -> SyntheticRunConfig:
    quick = bool(args.quick)
    tpr_fpr_pairs = _parse_tpr_fpr_pairs(args.tpr_fpr_pairs)
    return SyntheticRunConfig(
        protocols=_parse_protocol(args.protocol),
        tpr_fpr_pairs=tpr_fpr_pairs or tuple(QUICK_TPR_FPR_PAIRS if quick else DEFAULT_TPR_FPR_PAIRS),
        sample_sizes=tuple(args.sample_sizes or (QUICK_SAMPLE_SIZES if quick else DEFAULT_SAMPLE_SIZES)),
        calibration_sizes=tuple(
            args.calibration_sizes or (QUICK_CALIBRATION_SIZES if quick else DEFAULT_CALIBRATION_SIZES)
        ),
        prevalences=tuple(args.prevalences or (QUICK_PREVALENCES if quick else DEFAULT_PREVALENCES)),
        repeats=int(args.repeats if args.repeats is not None else (30 if quick else 100)),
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
    parser = argparse.ArgumentParser(description="Run count-level synthetic quantification experiments")
    parser.add_argument("--protocol", choices=["fixed-prevalence", "random-composition", "all"], default="all")
    parser.add_argument("--out-dir", type=Path, default=Path("results/synthetic"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="Use a small grid suitable for smoke tests")
    parser.add_argument(
        "--plot-only", action="store_true", help="Load raw parquet from --out-dir and regenerate summaries/plots"
    )
    parser.add_argument("--posterior-samples", type=int, default=1024)
    parser.add_argument("--q-grid-size", type=int, default=501)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--pushdown-beta-prior", type=float, default=0.5)
    parser.add_argument("--denominator-epsilon", type=float, default=1e-6)
    parser.add_argument("--n-jobs", type=int, default=1, help="Number of workers for synthetic evaluation")
    parser.add_argument(
        "--parallel-backend",
        choices=["process", "thread"],
        default="process",
        help="Parallel backend used when --n-jobs > 1",
    )
    parser.add_argument("--sample-sizes", nargs="*", type=int)
    parser.add_argument("--calibration-sizes", nargs="*", type=int)
    parser.add_argument("--prevalences", nargs="*", type=float)
    parser.add_argument(
        "--tpr-fpr-pairs",
        nargs="*",
        help="Pairs formatted as TPR,FPR, e.g. --tpr-fpr-pairs 0.9,0.1 0.7,0.3",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    if args.plot_only:
        raw_path = out_dir / "raw" / "synthetic_results.parquet"
        if not raw_path.exists():
            raise FileNotFoundError(f"cannot use --plot-only because raw results are missing: {raw_path}")
        _log(f"plot-only mode: loading raw results from {raw_path}")
        results = pd.read_parquet(raw_path)
    else:
        config = _build_config(args)
        results = run_synthetic_experiment(config)

    raw_path, summary_path, plot_paths = write_outputs(results, out_dir)
    _log(f"wrote raw results: {raw_path}")
    _log(f"wrote summary: {summary_path}")
    _log(f"wrote {len(plot_paths)} plots under: {out_dir / 'plots'}")


if __name__ == "__main__":
    main()
