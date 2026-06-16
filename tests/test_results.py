from __future__ import annotations

import math

import pandas as pd

from uaql.results import aggregate_tables, raw_result_path


def test_aggregate_tables_adds_grouped_standard_errors():
    raw = pd.DataFrame({
        "dataset": ["d1", "d1", "d1"],
        "method": ["cc", "cc", "acc"],
        "target_prevalence": [0.5, 0.5, 0.5],
        "AE": [1.0, 3.0, 10.0],
        "RAE": [2.0, 4.0, 20.0],
        "KLD": [0.1, 0.3, 1.0],
        "SE": [1.0, 9.0, 100.0],
        "bias": [1.0, 3.0, 10.0],
        "CI_SIZE": [0.2, 0.4, 1.0],
        "COVERED": [1.0, 0.0, 1.0],
    })

    per_dataset = aggregate_tables(raw)["per_dataset"]
    cc = per_dataset[(per_dataset["dataset"] == "d1") & (per_dataset["method"] == "cc")].iloc[0]
    acc = per_dataset[(per_dataset["dataset"] == "d1") & (per_dataset["method"] == "acc")].iloc[0]

    assert cc["AE"] == 2.0
    assert cc["KLD"] == 0.2
    assert math.isclose(cc["AE_STDERR"], 1.0)
    assert math.isclose(cc["KLD_STDERR"], 0.1)
    assert math.isnan(acc["AE_STDERR"])


def test_raw_result_path_supports_optional_namespace():
    assert raw_result_path("results", "d1", "cc", 0, 0).as_posix() == "results/raw/d1/cc/split_0_app_0.parquet"
    assert (
        raw_result_path("results", "d1", "cc", 0, 0, namespace="small_sample").as_posix()
        == "results/small_sample/raw/d1/cc/split_0_app_0.parquet"
    )
