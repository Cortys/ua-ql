from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import pandas as pd

from uaql.config import load_config_dir
from uaql.datasets import load_dataset
from uaql.evaluation import metric_row
from uaql.experiment import _predict_positive_prevalence, _resolve_evaluation_samples
from uaql.methods import make_quantifier
from uaql.preprocessing import make_classifier


METHODS = (
    ("bayesian_cc", "BCC"),
    ("mean_finite_sample_pushdown_acc", "FS-UP-ACC"),
)
REGIONS = (
    ("intervals", "central percentile"),
    ("hpd", "HPD"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare central and HPD Bayesian interval summaries")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--experiment-file", default="small_sample_experiment.yaml")
    parser.add_argument("--out-dir", type=Path, default=Path("results/interval_region_sensitivity/small_sample"))
    parser.add_argument("--datasets", nargs="*", help="Optional dataset subset")
    parser.add_argument("--split-seeds", nargs="*", type=int, help="Optional split seed subset")
    parser.add_argument("--app-seeds", nargs="*", type=int, help="Optional APP seed subset")
    parser.add_argument("--reuse-raw", action="store_true", help="Reuse existing raw parquet if present")
    return parser.parse_args()


def _se(values: pd.Series) -> float:
    finite = pd.to_numeric(values, errors="coerce").dropna()
    if len(finite) <= 1:
        return float("nan")
    return float(finite.std(ddof=1) / math.sqrt(len(finite)))


def _configured_datasets(resolved: dict[str, Any], requested: list[str] | None) -> list[str]:
    datasets_cfg = resolved["datasets"]
    datasets = list(datasets_cfg.get("enabled", sorted(datasets_cfg.get("datasets", {}).keys())))
    if requested:
        requested_set = set(requested)
        missing = sorted(requested_set - set(datasets))
        if missing:
            raise ValueError(f"requested datasets are not enabled by the config: {missing}")
        datasets = [dataset for dataset in datasets if dataset in requested_set]
    return datasets


def _configured_seeds(resolved: dict[str, Any], split_seeds: list[int] | None, app_seeds: list[int] | None):
    seeds_cfg = resolved.get("seeds", {})
    return (
        [int(seed) for seed in (split_seeds or seeds_cfg.get("split_seeds", [0]))],
        [int(seed) for seed in (app_seeds or seeds_cfg.get("app_seeds", [0]))],
    )


def _make_quantifier(method: str, bundle, resolved: dict[str, Any], split_seed: int):
    method_cfg = dict(resolved["methods"].get(method, {}))
    method_cfg["val_split"] = (bundle.X_val, bundle.y_val)
    method_cfg["region"] = REGIONS[0][0]

    merged = dict(resolved)
    merged["methods"] = dict(resolved["methods"])
    merged["methods"][method] = method_cfg

    classifier = make_classifier(merged, random_state=split_seed)
    quantifier = make_quantifier(method, classifier=classifier, config=merged)
    quantifier.fit(bundle.X_train, bundle.y_train)
    return quantifier


def run_sensitivity(args: argparse.Namespace) -> pd.DataFrame:
    cfg = load_config_dir(args.config_dir, experiment_file=args.experiment_file)
    resolved = cfg.resolved
    datasets = _configured_datasets(resolved, args.datasets)
    split_seeds, app_seeds = _configured_seeds(resolved, args.split_seeds, args.app_seeds)
    confidence_level = float(resolved.get("evaluation", {}).get("confidence_level", 0.95))

    rows: list[dict[str, Any]] = []
    total_jobs = len(datasets) * len(split_seeds) * len(app_seeds) * len(METHODS)
    completed_jobs = 0

    for dataset in datasets:
        for split_seed in split_seeds:
            bundle = load_dataset(dataset, split_seed=split_seed, config=resolved)
            samples_by_app_seed = {
                app_seed: _resolve_evaluation_samples(bundle, resolved=resolved, app_seed=app_seed)
                for app_seed in app_seeds
            }
            for method, method_label in METHODS:
                quantifier = _make_quantifier(method, bundle, resolved, split_seed=split_seed)
                for app_seed, samples in samples_by_app_seed.items():
                    for sample in samples:
                        for region, region_label in REGIONS:
                            quantifier.region = region
                            pred_q, ci_low, ci_high, warning_flags = _predict_positive_prevalence(
                                quantifier,
                                sample.X_sample,
                                confidence_level=confidence_level,
                            )
                            metrics = metric_row(sample.realized_prevalence, pred_q, ci_low=ci_low, ci_high=ci_high)
                            rows.append({
                                "dataset": dataset,
                                "method": method,
                                "method_label": method_label,
                                "region": region,
                                "region_label": region_label,
                                "split_seed": int(split_seed),
                                "app_seed": int(app_seed),
                                "sample_id": sample.sample_id,
                                "target_prevalence": float(sample.target_prevalence),
                                "true_prevalence": float(sample.realized_prevalence),
                                "sample_size": int(sample.sample_size),
                                "predicted_prevalence": float(pred_q),
                                "ci_low": float(ci_low),
                                "ci_high": float(ci_high),
                                "confidence_level": confidence_level,
                                "warning_flags": ";".join(warning_flags),
                                **metrics,
                            })
                completed_jobs += len(app_seeds)
                print(
                    f"completed {completed_jobs}/{total_jobs}: {dataset}, split={split_seed}, method={method}",
                    flush=True,
                )

    return pd.DataFrame(rows)


def summarize(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_dataset = (
        raw.groupby(["dataset", "method", "method_label", "region", "region_label"], as_index=False)
        .agg(
            AE=("AE", "mean"),
            KLD=("KLD", "mean"),
            CI_SIZE=("CI_SIZE", "mean"),
            COVERED=("COVERED", "mean"),
        )
        .sort_values(["method", "region", "dataset"])
    )
    summary = (
        per_dataset.groupby(["method", "method_label", "region", "region_label"], as_index=False)
        .agg(
            AE=("AE", "mean"),
            KLD=("KLD", "mean"),
            CI_SIZE=("CI_SIZE", "mean"),
            CI_SIZE_SE=("CI_SIZE", _se),
            COVERED=("COVERED", "mean"),
            COVERED_SE=("COVERED", _se),
            n_datasets=("dataset", "nunique"),
        )
        .sort_values(["region", "method"])
    )
    return per_dataset, summary


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / "interval_region_sensitivity_raw.parquet"

    if args.reuse_raw and raw_path.exists():
        raw = pd.read_parquet(raw_path)
    else:
        raw = run_sensitivity(args)
        raw.to_parquet(raw_path, index=False)

    per_dataset, summary = summarize(raw)
    per_dataset.to_csv(args.out_dir / "interval_region_sensitivity_per_dataset.csv", index=False)
    per_dataset.to_parquet(args.out_dir / "interval_region_sensitivity_per_dataset.parquet", index=False)
    summary.to_csv(args.out_dir / "interval_region_sensitivity_summary.csv", index=False)
    summary.to_parquet(args.out_dir / "interval_region_sensitivity_summary.parquet", index=False)

    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"wrote interval-region sensitivity artifacts to {args.out_dir}")


if __name__ == "__main__":
    main()
