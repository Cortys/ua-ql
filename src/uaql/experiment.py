from __future__ import annotations
from quapy.method.base import BaseQuantifier
from quapy.method.confidence import WithConfidenceABC, ConfidenceIntervals, HPDRegion1D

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


def _predict_positive_prevalence(
    quantifier: BaseQuantifier, X_sample, confidence_level: float
) -> tuple[float, float, float, list[str]]:
    warnings: list[str] = []
    if isinstance(quantifier, WithConfidenceABC):
        prev, region = quantifier.quantify_conf(X_sample, confidence_level)
        prev = np.asarray(prev, dtype=float)
        assert isinstance(region, (ConfidenceIntervals, HPDRegion1D))
        i_low = float(region.I_low[1])
        i_high = float(region.I_high[1])
    else:
        prev = np.asarray(quantifier.quantify(X_sample), dtype=float)
        i_low = float("nan")
        i_high = float("nan")
        warnings.append("no_confidence_interval")

    if prev.ndim != 1 or len(prev) != 2:
        warnings.append("invalid_prevalence_shape")
        return float("nan"), float("nan"), float("nan"), warnings

    if not np.isfinite(prev).all():
        warnings.append("non_finite_prevalence")
        return float("nan"), float("nan"), float("nan"), warnings

    if prev.sum() <= 0:
        warnings.append("non_positive_prevalence_sum")
        return float("nan"), float("nan"), float("nan"), warnings

    prev = prev / prev.sum()
    if (prev < 0).any() or (prev > 1).any():
        warnings.append("prevalence_out_of_bounds")

    return float(np.clip(prev[1], 0.0, 1.0)), i_low, i_high, warnings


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
    experiment_file: str = "experiment.yaml",
    method_overrides: dict[str, Any] | None = None,
    method_suffix: str | None = None,
) -> Path:
    cfg = load_config_dir(config_dir, experiment_file=experiment_file)
    resolved = cfg.resolved

    bundle = load_dataset(dataset, split_seed=split_seed, config=resolved)

    method_cfg = dict(resolved["methods"].get(method, {}))
    method_cfg["val_split"] = (bundle.X_val, bundle.y_val)

    if method_overrides is not None:
        method_cfg.update(method_overrides)

    result_method = method if method_suffix is None else f"{method}_{method_suffix}"

    merged_for_method = dict(resolved)
    merged_for_method["methods"] = dict(resolved["methods"])
    merged_for_method["methods"][method] = method_cfg

    classifier = make_classifier(merged_for_method, random_state=split_seed)
    quantifier = make_quantifier(method, classifier=classifier, config=merged_for_method)
    quantifier.fit(bundle.X_train, bundle.y_train)

    samples = _resolve_evaluation_samples(
        bundle,
        resolved=resolved,
        app_seed=app_seed,
    )
    confidence_level = float(resolved.get("evaluation", {}).get("confidence_level", 0.95))

    rows: list[dict[str, Any]] = []
    for sample in samples:
        start = time.perf_counter()
        pred_q = float("nan")
        ci_low = float("nan")
        ci_high = float("nan")
        status = sample.status
        warning_flags: list[str] = []

        try:
            pred_q, ci_low, ci_high, warning_flags = _predict_positive_prevalence(
                quantifier, sample.X_sample, confidence_level=confidence_level
            )
            if not math.isfinite(pred_q):
                status = "prediction_invalid"
        except Exception as exc:
            status = f"error:{type(exc).__name__}"
            warning_flags.append(str(exc))

        runtime = time.perf_counter() - start
        metrics = metric_row(sample.realized_prevalence, pred_q, ci_low=ci_low, ci_high=ci_high)

        rows.append({
            "dataset": dataset,
            "method": result_method,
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
            "runtime_seconds": float(runtime),
            "status": status,
            "warning_flags": ";".join(warning_flags),
        })

    output_cfg = resolved.get("output", {})
    out_path = raw_result_path(
        base_dir=output_cfg.get("base_dir", "results"),
        namespace=output_cfg.get("namespace"),
        dataset=dataset,
        method=result_method,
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
                "result_method": result_method,
                "method_overrides": method_overrides or {},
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
