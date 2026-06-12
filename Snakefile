import itertools

import yaml


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base, update):
    merged = dict(base)
    for key, value in update.items():
        old = merged.get(key)
        if isinstance(old, dict) and isinstance(value, dict):
            merged[key] = deep_merge(old, value)
        else:
            merged[key] = value
    return merged


def load_settings():
    defaults_cfg = load_yaml("config/defaults.yaml")
    experiment_cfg = load_yaml("config/experiment.yaml")
    resolved_cfg = deep_merge(defaults_cfg, experiment_cfg)

    datasets_cfg = load_yaml("config/datasets.yaml")
    methods_cfg = load_yaml("config/methods.yaml")

    all_datasets = datasets_cfg.get("datasets", {})
    datasets = datasets_cfg.get("enabled", sorted(all_datasets.keys()))
    methods = methods_cfg.get("enabled", [])
    split_seeds = resolved_cfg.get("seeds", {}).get("split_seeds", [0])
    app_seeds = resolved_cfg.get("seeds", {}).get("app_seeds", [0])
    base_dir = resolved_cfg.get("output", {}).get("base_dir", "results")
    dataset_app_seeds = {}
    for dataset in datasets:
        dataset_cfg = all_datasets.get(dataset, {})
        source = dataset_cfg.get("source", "quapy_uci")
        dataset_app_seeds[dataset] = [0] if source in {"quapy_lequa2022", "quapy_lequa2024"} else app_seeds
    return datasets, methods, split_seeds, app_seeds, dataset_app_seeds, base_dir


DATASETS, METHODS, SPLIT_SEEDS, APP_SEEDS, DATASET_APP_SEEDS, BASE_DIR = load_settings()
RAW_TARGETS = [
    f"{BASE_DIR}/raw/{dataset}/{method}/split_{split_seed}_app_{app_seed}.parquet"
    for dataset in DATASETS
    for method in METHODS
    for split_seed in SPLIT_SEEDS
    for app_seed in DATASET_APP_SEEDS[dataset]
]

rule all:
    input:
        RAW_TARGETS,
        f"{BASE_DIR}/aggregated/per_dataset.parquet",
        f"{BASE_DIR}/aggregated/per_dataset.csv",
        f"{BASE_DIR}/aggregated/per_method.parquet",
        f"{BASE_DIR}/aggregated/per_method.csv",
        f"{BASE_DIR}/aggregated/per_prevalence.parquet",
        f"{BASE_DIR}/aggregated/per_prevalence.csv",
        f"{BASE_DIR}/aggregated/global.parquet",
        f"{BASE_DIR}/aggregated/global.csv",
        f"{BASE_DIR}/aggregated/per_dataset_mae_table.csv",
        f"{BASE_DIR}/aggregated/per_dataset_mrae_table.csv",
        f"{BASE_DIR}/aggregated/per_dataset_kld_table.csv",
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
        f"{BASE_DIR}/aggregated/per_dataset.csv",
        f"{BASE_DIR}/aggregated/per_method.parquet",
        f"{BASE_DIR}/aggregated/per_method.csv",
        f"{BASE_DIR}/aggregated/per_prevalence.parquet",
        f"{BASE_DIR}/aggregated/per_prevalence.csv",
        f"{BASE_DIR}/aggregated/global.parquet",
        f"{BASE_DIR}/aggregated/global.csv",
        f"{BASE_DIR}/aggregated/per_dataset_mae_table.csv",
        f"{BASE_DIR}/aggregated/per_dataset_mrae_table.csv",
        f"{BASE_DIR}/aggregated/per_dataset_kld_table.csv",
    shell:
        "python scripts/aggregate_results.py --config-dir config --results-dir {BASE_DIR} --out-dir {BASE_DIR}/aggregated && "
        "python scripts/per_dataset_mae_table.py --config-dir config --input {BASE_DIR}/aggregated/per_dataset.parquet "
        "--metric AE --output {BASE_DIR}/aggregated/per_dataset_mae_table.csv && "
        "python scripts/per_dataset_mae_table.py --config-dir config --input {BASE_DIR}/aggregated/per_dataset.parquet "
        "--metric RAE --output {BASE_DIR}/aggregated/per_dataset_mrae_table.csv && "
        "python scripts/per_dataset_mae_table.py --config-dir config --input {BASE_DIR}/aggregated/per_dataset.parquet "
        "--metric KLD --output {BASE_DIR}/aggregated/per_dataset_kld_table.csv"


rule export_environment:
    output:
        f"{BASE_DIR}/reports/environment.json"
    shell:
        "python scripts/export_environment.py --output {output}"
