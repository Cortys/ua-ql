from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from uaql.config import load_config_dir
from uaql.datasets import load_dataset
from uaql.evaluation import metric_row
from uaql.methods import make_quantifier
from uaql.preprocessing import make_classifier
from uaql.protocol import generate_app_samples
from uaql.results import raw_result_path, write_metadata, write_raw_results
from uaql.utils import git_commit_hash, utc_timestamp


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
        metrics = metric_row(sample.realized_prevalence, pred_q)

        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "split_seed": int(split_seed),
                "app_seed": int(app_seed),
                "sample_id": sample.sample_id,
                "target_prevalence": float(sample.target_prevalence),
                "true_prevalence": float(sample.realized_prevalence),
                "sample_size": int(len(sample.y_sample)),
                "predicted_prevalence": float(pred_q),
                "AE": metrics["AE"],
                "SE": metrics["SE"],
                "bias": metrics["bias"],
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
