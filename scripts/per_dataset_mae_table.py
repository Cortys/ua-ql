from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from uaql.config import load_config_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a dataset-by-method metric table from per-dataset aggregates")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/aggregated/per_dataset.parquet"),
        help="Path to per_dataset aggregate table (.parquet or .csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/aggregated/per_dataset_mae_table.csv"),
        help="Path to write the pivoted metric CSV",
    )
    parser.add_argument("--metric", default="AE", help="Metric column to pivot, e.g. AE, RAE, or KLD")
    parser.add_argument("--config-dir", default="config", help="Config directory used to filter enabled methods")
    parser.add_argument("--experiment-file", default="experiment.yaml")
    return parser.parse_args()


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"unsupported input format {path.suffix!r}; expected .parquet or .csv")


def main() -> None:
    args = parse_args()
    df = read_table(args.input)
    required = {"dataset", "method", args.metric}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"input table is missing required columns: {missing}")

    enabled_methods = list(load_config_dir(args.config_dir, experiment_file=args.experiment_file).resolved.get("enabled_methods", []))
    if enabled_methods:
        df = df[df["method"].isin(enabled_methods)]
    if df.empty:
        raise ValueError("no per-dataset rows remain after filtering to enabled methods")

    table = df.pivot(index="dataset", columns="method", values=args.metric).sort_index()
    columns = [method for method in enabled_methods if method in table.columns] or sorted(table.columns)
    table = table.reindex(columns, axis=1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=True)
    print(args.output)


if __name__ == "__main__":
    main()
