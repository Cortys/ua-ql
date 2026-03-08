import itertools
from pathlib import Path

import yaml


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_settings():
    datasets_cfg = load_yaml("config/datasets.yaml")
    methods_cfg = load_yaml("config/methods.yaml")
    experiment_cfg = load_yaml("config/experiment.yaml")

    datasets = sorted(datasets_cfg.get("datasets", {}).keys())
    methods = methods_cfg.get("enabled", [])
    split_seeds = experiment_cfg.get("seeds", {}).get("split_seeds", [0])
    app_seeds = experiment_cfg.get("seeds", {}).get("app_seeds", [0])
    base_dir = experiment_cfg.get("output", {}).get("base_dir", "results")
    return datasets, methods, split_seeds, app_seeds, base_dir


DATASETS, METHODS, SPLIT_SEEDS, APP_SEEDS, BASE_DIR = load_settings()
RAW_TARGETS = [
    f"{BASE_DIR}/raw/{dataset}/{method}/split_{split_seed}_app_{app_seed}.parquet"
    for dataset, method, split_seed, app_seed in itertools.product(DATASETS, METHODS, SPLIT_SEEDS, APP_SEEDS)
]

rule all:
    input:
        RAW_TARGETS,
        f"{BASE_DIR}/aggregated/per_dataset.parquet",
        f"{BASE_DIR}/aggregated/per_method.parquet",
        f"{BASE_DIR}/aggregated/per_prevalence.parquet",
        f"{BASE_DIR}/aggregated/global.parquet",
        f"{BASE_DIR}/reports/environment.json",


rule run_experiment:
    output:
        f"{BASE_DIR}/raw/{{dataset}}/{{method}}/split_{{split_seed}}_app_{{app_seed}}.parquet"
    params:
        config_dir="config"
    shell:
        "python scripts/run_experiment.py "
        "--config-dir {params.config_dir} "
        "--dataset {wildcards.dataset} "
        "--method {wildcards.method} "
        "--split-seed {wildcards.split_seed} "
        "--app-seed {wildcards.app_seed}"


rule aggregate_results:
    input:
        RAW_TARGETS
    output:
        f"{BASE_DIR}/aggregated/per_dataset.parquet",
        f"{BASE_DIR}/aggregated/per_method.parquet",
        f"{BASE_DIR}/aggregated/per_prevalence.parquet",
        f"{BASE_DIR}/aggregated/global.parquet",
    shell:
        "python scripts/aggregate_results.py --results-dir {BASE_DIR} --out-dir {BASE_DIR}/aggregated"


rule export_environment:
    output:
        f"{BASE_DIR}/reports/environment.json"
    shell:
        "python scripts/export_environment.py --output {output}"
