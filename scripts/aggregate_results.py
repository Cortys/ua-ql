from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from uaql.config import load_config_dir
from uaql.results import aggregate_tables, write_aggregates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate benchmark raw results")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="results/aggregated")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    raw_files = sorted(results_dir.glob("raw/*/*/*.parquet"))
    if not raw_files:
        raise FileNotFoundError("no raw parquet files found")

    frames = [pd.read_parquet(path) for path in raw_files]
    raw = pd.concat(frames, ignore_index=True)
    enabled_methods = list(load_config_dir(args.config_dir).resolved.get("enabled_methods", []))
    if enabled_methods:
        raw = raw[raw["method"].isin(enabled_methods)]
    if raw.empty:
        raise ValueError("no raw results remain after filtering to enabled methods")

    tables = aggregate_tables(raw)
    outputs = write_aggregates(tables, args.out_dir)
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
