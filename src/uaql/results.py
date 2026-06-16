from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


RAW_COLUMNS = [
    "dataset",
    "method",
    "split_seed",
    "app_seed",
    "sample_id",
    "target_prevalence",
    "true_prevalence",
    "sample_size",
    "predicted_prevalence",
    "AE",
    "RAE",
    "KLD",
    "SE",
    "bias",
    "ci_low",
    "ci_high",
    "CI_SIZE",
    "COVERED",
    "runtime_seconds",
    "status",
    "warning_flags",
]


def ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing result columns: {missing}")
    return df[RAW_COLUMNS]


def output_root(base_dir: str | Path, namespace: str | None = None) -> Path:
    root = Path(base_dir)
    return root / namespace if namespace else root


def raw_result_path(
    base_dir: str | Path,
    dataset: str,
    method: str,
    split_seed: int,
    app_seed: int,
    namespace: str | None = None,
) -> Path:
    return output_root(base_dir, namespace) / "raw" / dataset / method / f"split_{split_seed}_app_{app_seed}.parquet"


def write_raw_results(df: pd.DataFrame, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ensure_schema(df).to_parquet(out, index=False)
    return out


def write_metadata(path: str | Path, payload: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return out


NUMERIC_METRICS = ["AE", "RAE", "KLD", "SE", "bias", "CI_SIZE", "COVERED"]


def _aggregate_mean_and_stderr(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    means = df.groupby(keys, as_index=False)[NUMERIC_METRICS].mean()
    stderrs = df.groupby(keys, as_index=False)[NUMERIC_METRICS].sem().rename(
        columns={metric: f"{metric}_STDERR" for metric in NUMERIC_METRICS}
    )
    return means.merge(stderrs, on=keys, how="left")


def aggregate_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    global_row = {metric: float(df[metric].mean()) for metric in NUMERIC_METRICS}
    global_row.update({f"{metric}_STDERR": float(df[metric].sem()) for metric in NUMERIC_METRICS})
    return {
        "per_dataset": _aggregate_mean_and_stderr(df, ["dataset", "method"]),
        "per_method": _aggregate_mean_and_stderr(df, ["method"]),
        "per_prevalence": _aggregate_mean_and_stderr(df, ["method", "target_prevalence"]),
        "global": pd.DataFrame([global_row]),
    }


def write_aggregates(tables: dict[str, pd.DataFrame], out_dir: str | Path) -> dict[str, Path]:
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    for name, table in tables.items():
        pq = base / f"{name}.parquet"
        csv = base / f"{name}.csv"
        table.to_parquet(pq, index=False)
        table.to_csv(csv, index=False)
        outputs[f"{name}_parquet"] = pq
        outputs[f"{name}_csv"] = csv
    return outputs
