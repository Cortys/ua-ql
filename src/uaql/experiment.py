from __future__ import annotations

from dataclasses import dataclass
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from uaql.config import load_config_dir
from uaql.datasets import DatasetBundle, load_dataset
from uaql.evaluation import metric_row
from uaql.methods import make_quantifier
from uaql.preprocessing import make_classifier
from uaql.protocol import generate_app_samples
from uaql.results import raw_result_path, write_metadata, write_raw_results
from uaql.utils import git_commit_hash, utc_timestamp


@dataclass(frozen=True)
class EvaluationSample:
    sample_id: str
    target_prevalence: float
    realized_prevalence: float
    X_sample: pd.DataFrame
    sample_size: int
    status: str


def _predict_positive_prevalence(quantifier, X_sample) -> tuple[float, list[str]]:
    warnings: list[str] = []
    prev = np.asarray(quantifier.quantify(X_sample), dtype=float)
    if prev.ndim != 1 or len(prev) != 2:
        warnings.append("invalid_prevalence_shape")
        return float("nan"), warnings

    if not np.isfinite(prev).all():
        warnings.append("non_finite_prevalence")
        return float("nan"), warnings

    if prev.sum() <= 0:
        warnings.append("non_positive_prevalence_sum")
        return float("nan"), warnings

    prev = prev / prev.sum()
    if (prev < 0).any() or (prev > 1).any():
        warnings.append("prevalence_out_of_bounds")

    return float(np.clip(prev[1], 0.0, 1.0)), warnings


def _credible_interval_from_samples(samples: np.ndarray, confidence_level: float) -> tuple[float, float]:
    alpha = (1.0 - confidence_level) / 2.0
    low = float(np.quantile(samples, alpha))
    high = float(np.quantile(samples, 1.0 - alpha))
    return low, high


def _credible_interval_from_discrete_grid(
    q_grid: np.ndarray,
    posterior: np.ndarray,
    confidence_level: float,
) -> tuple[float, float]:
    alpha = (1.0 - confidence_level) / 2.0
    cdf = np.cumsum(posterior)
    low_idx = int(np.searchsorted(cdf, alpha, side="left"))
    high_idx = int(np.searchsorted(cdf, 1.0 - alpha, side="left"))
    low_idx = int(np.clip(low_idx, 0, len(q_grid) - 1))
    high_idx = int(np.clip(high_idx, 0, len(q_grid) - 1))
    return float(q_grid[low_idx]), float(q_grid[high_idx])


def _extract_uncertainty_interval(quantifier, confidence_level: float) -> tuple[float, float, str]:
    # BayesianCC exposes posterior prevalence samples directly.
    if hasattr(quantifier, "get_prevalence_samples"):
        try:
            samples = np.asarray(quantifier.get_prevalence_samples(), dtype=float)
            if samples.ndim == 2 and samples.shape[1] >= 2:
                q_samples = samples[:, 1]
                low, high = _credible_interval_from_samples(q_samples, confidence_level)
                return low, high, "posterior_samples"
        except Exception:
            pass

    # PushdownACC exposes posterior q samples directly.
    q_samples = getattr(quantifier, "posterior_q_samples_", None)
    if q_samples is not None:
        q_samples = np.asarray(q_samples, dtype=float)
        if q_samples.size > 1 and np.isfinite(q_samples).all():
            low, high = _credible_interval_from_samples(q_samples, confidence_level)
            return low, high, "posterior_q_samples"

    # Discrete methods expose posterior masses on a q grid.
    q_grid = getattr(quantifier, "q_grid_", None)
    posterior = getattr(quantifier, "posterior_grid_", None)
    if q_grid is not None and posterior is not None:
        q_grid = np.asarray(q_grid, dtype=float)
        posterior = np.asarray(posterior, dtype=float)
        if q_grid.ndim == 1 and posterior.ndim == 1 and q_grid.shape == posterior.shape and np.isfinite(posterior).all():
            mass = float(posterior.sum())
            if mass > 0:
                posterior = posterior / mass
                low, high = _credible_interval_from_discrete_grid(q_grid, posterior, confidence_level)
                return low, high, "posterior_grid"

    return float("nan"), float("nan"), "not_available"


def _coerce_sample_frame(X_sample: Any, feature_columns: list[str]) -> pd.DataFrame:
    if isinstance(X_sample, pd.DataFrame):
        return X_sample.reset_index(drop=True)
    if isinstance(X_sample, np.ndarray):
        columns = feature_columns if X_sample.ndim == 2 and X_sample.shape[1] == len(feature_columns) else None
        return pd.DataFrame(X_sample, columns=columns).reset_index(drop=True)
    return pd.DataFrame(X_sample).reset_index(drop=True)


def _normalize_true_positive_prevalence(prevalence: Any) -> tuple[float, str]:
    prev = np.asarray(prevalence, dtype=float)
    if prev.ndim != 1 or len(prev) != 2:
        return float("nan"), "invalid_true_prevalence_shape"
    if not np.isfinite(prev).all():
        return float("nan"), "non_finite_true_prevalence"
    total = float(prev.sum())
    if total <= 0:
        return float("nan"), "non_positive_true_prevalence_sum"
    prev = prev / total
    return float(np.clip(prev[1], 0.0, 1.0)), "ok"


def _resolve_evaluation_samples(
    bundle: DatasetBundle,
    resolved: dict[str, Any],
    app_seed: int,
) -> list[EvaluationSample]:
    protocol_meta = bundle.metadata.get("evaluation_protocol", {})
    protocol_name = protocol_meta.get("name", "app")

    if protocol_name == "app":
        protocol_cfg = resolved["protocol"]
        samples = generate_app_samples(
            X_pool=bundle.X_test_pool,
            y_pool=bundle.y_test_pool,
            sample_size=int(protocol_cfg["sample_size"]),
            prevalences=[float(x) for x in protocol_cfg["prevalences"]],
            repeats_per_prevalence=int(protocol_cfg["repeats_per_prevalence"]),
            random_state=app_seed,
            allow_replacement=bool(protocol_cfg.get("allow_replacement", False)),
        )
        return [
            EvaluationSample(
                sample_id=sample.sample_id,
                target_prevalence=float(sample.target_prevalence),
                realized_prevalence=float(sample.realized_prevalence),
                X_sample=sample.X_sample,
                sample_size=int(len(sample.y_sample)),
                status=sample.status,
            )
            for sample in samples
        ]

    if protocol_meta.get("family") == "official_generator":
        evaluation_split = protocol_meta.get("evaluation_split", "test")
        generator_key = f"{evaluation_split}_generator"
        generator = bundle.evaluation_artifacts.get(generator_key)
        if generator is None:
            raise ValueError(f"missing evaluation artifact {generator_key!r} for protocol {protocol_name}")

        feature_columns = bundle.feature_metadata.get("columns", [])
        resolved_samples: list[EvaluationSample] = []
        for idx, (X_sample, true_prevalence) in enumerate(generator()):
            true_q, status = _normalize_true_positive_prevalence(true_prevalence)
            X_frame = _coerce_sample_frame(X_sample, feature_columns)
            resolved_samples.append(
                EvaluationSample(
                    sample_id=f"{evaluation_split}_{idx:04d}",
                    target_prevalence=true_q,
                    realized_prevalence=true_q,
                    X_sample=X_frame,
                    sample_size=int(len(X_frame)),
                    status=status,
                )
            )
        return resolved_samples

    raise ValueError(f"unsupported evaluation protocol {protocol_name!r}")


def run_single_job(
    config_dir: str | Path,
    dataset: str,
    method: str,
    split_seed: int,
    app_seed: int,
) -> Path:
    cfg = load_config_dir(config_dir)
    resolved = cfg.resolved

    bundle = load_dataset(dataset, split_seed=split_seed, config=resolved)

    method_cfg = dict(resolved["methods"].get(method, {}))
    method_cfg["val_split"] = (bundle.X_val, bundle.y_val)
    merged_for_method = dict(resolved)
    merged_for_method["methods"] = dict(resolved["methods"])
    merged_for_method["methods"][method] = method_cfg

    classifier = make_classifier(merged_for_method, random_state=split_seed)
    quantifier = make_quantifier(method, classifier=classifier, config=merged_for_method)
    quantifier.fit(bundle.X_train, bundle.y_train)

    samples = _resolve_evaluation_samples(bundle, resolved=resolved, app_seed=app_seed)
    confidence_level = float(resolved.get("evaluation", {}).get("confidence_level", 0.95))

    rows: list[dict[str, Any]] = []
    for sample in samples:
        start = time.perf_counter()
        pred_q = float("nan")
        status = sample.status
        warning_flags: list[str] = []

        try:
            pred_q, warning_flags = _predict_positive_prevalence(quantifier, sample.X_sample)
            if not math.isfinite(pred_q):
                status = "prediction_invalid"
        except Exception as exc:
            status = f"error:{type(exc).__name__}"
            warning_flags.append(str(exc))

        runtime = time.perf_counter() - start
        ci_low, ci_high, uncertainty_source = _extract_uncertainty_interval(quantifier, confidence_level)
        metrics = metric_row(sample.realized_prevalence, pred_q, ci_low=ci_low, ci_high=ci_high)

        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "split_seed": int(split_seed),
                "app_seed": int(app_seed),
                "sample_id": sample.sample_id,
                "target_prevalence": float(sample.target_prevalence),
                "true_prevalence": float(sample.realized_prevalence),
                "sample_size": int(sample.sample_size),
                "predicted_prevalence": float(pred_q),
                "AE": metrics["AE"],
                "SE": metrics["SE"],
                "bias": metrics["bias"],
                "RAE": metrics["RAE"],
                "KLD": metrics["KLD"],
                "ci_low": ci_low,
                "ci_high": ci_high,
                "CI_SIZE": metrics["CI_SIZE"],
                "COVERED": metrics["COVERED"],
                "uncertainty_source": uncertainty_source,
                "runtime_seconds": float(runtime),
                "status": status,
                "warning_flags": ";".join(warning_flags),
            }
        )

    out_path = raw_result_path(
        base_dir=resolved.get("output", {}).get("base_dir", "results"),
        dataset=dataset,
        method=method,
        split_seed=split_seed,
        app_seed=app_seed,
    )
    out_path = write_raw_results(pd.DataFrame(rows), out_path)

    if resolved.get("output", {}).get("save_metadata", True):
        metadata_path = out_path.with_suffix(".metadata.json")
        write_metadata(
            metadata_path,
            {
                "timestamp": utc_timestamp(),
                "dataset": dataset,
                "method": method,
                "split_seed": split_seed,
                "app_seed": app_seed,
                "dataset_metadata": bundle.metadata,
                "feature_metadata": bundle.feature_metadata,
                "resolved_config": resolved,
                "git": {
                    "repo": git_commit_hash(Path(__file__).resolve().parents[2]),
                    "quapy": git_commit_hash(Path(__file__).resolve().parents[2] / "libs" / "quapy"),
                },
            },
        )

    return out_path
