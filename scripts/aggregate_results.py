from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from uaql.config import load_config_dir
from uaql.results import aggregate_tables, write_aggregates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate benchmark raw results")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--experiment-file", default="experiment.yaml")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="results/aggregated")
    return parser.parse_args()


def _configured_app_datasets(resolved: dict) -> set[str]:
    datasets_cfg = resolved.get("datasets", {})
    enabled = datasets_cfg.get("enabled", sorted(datasets_cfg.get("datasets", {}).keys()))
    all_datasets = datasets_cfg.get("datasets", {})
    return {
        dataset
        for dataset in enabled
        if all_datasets.get(dataset, {}).get("source", "quapy_uci")
        not in {"quapy_lequa2022", "quapy_lequa2024"}
    }


def _filter_to_configured_run(raw: pd.DataFrame, resolved: dict) -> pd.DataFrame:
    datasets_cfg = resolved.get("datasets", {})
    all_datasets = datasets_cfg.get("datasets", {})
    enabled_datasets = list(datasets_cfg.get("enabled", sorted(all_datasets.keys())))
    enabled_methods = list(resolved.get("enabled_methods", []))
    split_seeds = [int(seed) for seed in resolved.get("seeds", {}).get("split_seeds", [0])]
    app_seeds = [int(seed) for seed in resolved.get("seeds", {}).get("app_seeds", [0])]

    raw = raw[raw["dataset"].isin(enabled_datasets)]
    if enabled_methods:
        raw = raw[raw["method"].isin(enabled_methods)]
    raw = raw[raw["split_seed"].isin(split_seeds)]
    raw = raw[raw["app_seed"].isin(app_seeds)]

    protocol_cfg = resolved.get("protocol", {})
    if protocol_cfg.get("name", "app") == "app":
        app_datasets = _configured_app_datasets(resolved)
        app_mask = raw["dataset"].isin(app_datasets)
        sample_size = int(protocol_cfg["sample_size"])
        prevalences = {round(float(prevalence), 12) for prevalence in protocol_cfg["prevalences"]}
        app_matches_config = raw["sample_size"].eq(sample_size) & raw["target_prevalence"].round(12).isin(prevalences)
        raw = raw[~app_mask | app_matches_config]

    return raw


def main() -> None:
    args = parse_args()
    cfg = load_config_dir(args.config_dir, experiment_file=args.experiment_file)
    results_dir = Path(args.results_dir)
    raw_files = sorted(results_dir.glob("raw/*/*/*.parquet"))
    if not raw_files:
        raise FileNotFoundError("no raw parquet files found")

    frames = [pd.read_parquet(path) for path in raw_files]
    raw = pd.concat(frames, ignore_index=True)
    raw = _filter_to_configured_run(raw, cfg.resolved)
    if raw.empty:
        raise ValueError("no raw results remain after filtering to the configured run")

    tables = aggregate_tables(raw)
    outputs = write_aggregates(tables, args.out_dir)
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
