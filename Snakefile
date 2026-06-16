import itertools

import yaml


PROFILES = {
    "default": {"experiment_file": "experiment.yaml"},
    "small_sample": {"experiment_file": "small_sample_experiment.yaml"},
}

PLOT_METHODS = {
    "acc": ["cc", "acc", "bayesian_cc", "mean_finite_sample_pushdown_acc"],
    "pacc": ["pcc", "pacc", "pushdown_pacc_reject_small_denominator", "pushdown_pacc_fisher_030_reject_small_denominator"],
}
PLOT_SPLIT_SEED = 0
PLOT_APP_SEED = 0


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


def output_root(base_dir, namespace):
    return f"{base_dir}/{namespace}" if namespace else base_dir


def resolve_datasets_config(datasets_cfg, overrides):
    resolved = deep_merge(datasets_cfg, overrides) if overrides else dict(datasets_cfg)
    exclude = set(resolved.get("exclude", []) or [])
    if exclude:
        all_datasets = resolved.get("datasets", {})
        enabled = resolved.get("enabled", sorted(all_datasets.keys()))
        resolved["enabled"] = [dataset for dataset in enabled if dataset not in exclude]
    return resolved


def load_settings(experiment_file):
    defaults_cfg = load_yaml("config/defaults.yaml")
    experiment_cfg = load_yaml(f"config/{experiment_file}")
    resolved_cfg = deep_merge(defaults_cfg, experiment_cfg)

    datasets_cfg = load_yaml("config/datasets.yaml")
    dataset_overrides = resolved_cfg.get("datasets", {})
    resolved_datasets_cfg = resolve_datasets_config(datasets_cfg, dataset_overrides)
    methods_cfg = load_yaml("config/methods.yaml")

    all_datasets = resolved_datasets_cfg.get("datasets", {})
    datasets = resolved_datasets_cfg.get("enabled", sorted(all_datasets.keys()))
    methods = methods_cfg.get("enabled", [])
    split_seeds = resolved_cfg.get("seeds", {}).get("split_seeds", [0])
    app_seeds = resolved_cfg.get("seeds", {}).get("app_seeds", [0])
    output_cfg = resolved_cfg.get("output", {})
    base_dir = output_cfg.get("base_dir", "results")
    namespace = output_cfg.get("namespace")
    dataset_app_seeds = {}
    for dataset in datasets:
        dataset_cfg = all_datasets.get(dataset, {})
        source = dataset_cfg.get("source", "quapy_uci")
        dataset_app_seeds[dataset] = [0] if source in {"quapy_lequa2022", "quapy_lequa2024"} else app_seeds
    return {
        "experiment_file": experiment_file,
        "datasets": datasets,
        "methods": methods,
        "split_seeds": split_seeds,
        "app_seeds": app_seeds,
        "dataset_app_seeds": dataset_app_seeds,
        "base_dir": base_dir,
        "namespace": namespace,
        "output_root": output_root(base_dir, namespace),
    }


SETTINGS = {name: load_settings(**profile) for name, profile in PROFILES.items()}
DEFAULT_SETTINGS = SETTINGS["default"]
SMALL_SAMPLE_SETTINGS = SETTINGS["small_sample"]


def raw_targets(settings):
    return [
        f"{settings['output_root']}/raw/{dataset}/{method}/split_{split_seed}_app_{app_seed}.parquet"
        for dataset in settings["datasets"]
        for method in settings["methods"]
        for split_seed in settings["split_seeds"]
        for app_seed in settings["dataset_app_seeds"][dataset]
    ]


def aggregate_targets(settings):
    output = settings["output_root"]
    return [
        f"{output}/aggregated/per_dataset.parquet",
        f"{output}/aggregated/per_dataset.csv",
        f"{output}/aggregated/per_method.parquet",
        f"{output}/aggregated/per_method.csv",
        f"{output}/aggregated/per_prevalence.parquet",
        f"{output}/aggregated/per_prevalence.csv",
        f"{output}/aggregated/global.parquet",
        f"{output}/aggregated/global.csv",
        f"{output}/aggregated/per_dataset_mae_table.csv",
        f"{output}/aggregated/per_dataset_mrae_table.csv",
        f"{output}/aggregated/per_dataset_kld_table.csv",
    ]


def plot_targets(settings):
    return [
        f"{settings['output_root']}/plots/{evaluation}/{dataset}.pdf"
        for evaluation in PLOT_METHODS
        for dataset in settings["datasets"]
    ]


def plot_raw_inputs(settings, wildcards):
    return [
        f"{settings['output_root']}/raw/{wildcards.dataset}/{method}/split_{PLOT_SPLIT_SEED}_app_{PLOT_APP_SEED}.parquet"
        for method in PLOT_METHODS[wildcards.evaluation]
    ]


RAW_TARGETS = list(itertools.chain.from_iterable(raw_targets(settings) for settings in SETTINGS.values()))
AGGREGATE_TARGETS = list(itertools.chain.from_iterable(aggregate_targets(settings) for settings in SETTINGS.values()))
PLOT_TARGETS = list(itertools.chain.from_iterable(plot_targets(settings) for settings in SETTINGS.values()))
ENVIRONMENT_TARGETS = [f"{settings['output_root']}/reports/environment.json" for settings in SETTINGS.values()]
ALL_TARGETS = RAW_TARGETS + AGGREGATE_TARGETS + PLOT_TARGETS + ENVIRONMENT_TARGETS

rule all:
    input:
        ALL_TARGETS,


rule run_experiment:
    output:
        f"{DEFAULT_SETTINGS['output_root']}/raw/{{dataset}}/{{method}}/split_{{split_seed}}_app_{{app_seed}}.parquet"
    params:
        config_dir="config",
        experiment_file=DEFAULT_SETTINGS["experiment_file"],
    shell:
        "python scripts/run_experiment.py "
        "--config-dir {params.config_dir} "
        "--experiment-file {params.experiment_file} "
        "--dataset {wildcards.dataset} "
        "--method {wildcards.method} "
        "--split-seed {wildcards.split_seed} "
        "--app-seed {wildcards.app_seed}"


rule run_small_sample_experiment:
    output:
        f"{SMALL_SAMPLE_SETTINGS['output_root']}/raw/{{dataset}}/{{method}}/split_{{split_seed}}_app_{{app_seed}}.parquet"
    params:
        config_dir="config",
        experiment_file=SMALL_SAMPLE_SETTINGS["experiment_file"],
    shell:
        "python scripts/run_experiment.py "
        "--config-dir {params.config_dir} "
        "--experiment-file {params.experiment_file} "
        "--dataset {wildcards.dataset} "
        "--method {wildcards.method} "
        "--split-seed {wildcards.split_seed} "
        "--app-seed {wildcards.app_seed}"


rule aggregate_results:
    input:
        raw_targets(DEFAULT_SETTINGS)
    output:
        aggregate_targets(DEFAULT_SETTINGS)
    params:
        config_dir="config",
        experiment_file=DEFAULT_SETTINGS["experiment_file"],
        results_dir=DEFAULT_SETTINGS["output_root"],
        out_dir=f"{DEFAULT_SETTINGS['output_root']}/aggregated",
    shell:
        "python scripts/aggregate_results.py --config-dir {params.config_dir} --experiment-file {params.experiment_file} "
        "--results-dir {params.results_dir} --out-dir {params.out_dir} && "
        "python scripts/per_dataset_mae_table.py --config-dir {params.config_dir} --experiment-file {params.experiment_file} "
        "--input {params.out_dir}/per_dataset.parquet --metric AE --output {params.out_dir}/per_dataset_mae_table.csv && "
        "python scripts/per_dataset_mae_table.py --config-dir {params.config_dir} --experiment-file {params.experiment_file} "
        "--input {params.out_dir}/per_dataset.parquet --metric RAE --output {params.out_dir}/per_dataset_mrae_table.csv && "
        "python scripts/per_dataset_mae_table.py --config-dir {params.config_dir} --experiment-file {params.experiment_file} "
        "--input {params.out_dir}/per_dataset.parquet --metric KLD --output {params.out_dir}/per_dataset_kld_table.csv"


rule aggregate_small_sample_results:
    input:
        raw_targets(SMALL_SAMPLE_SETTINGS)
    output:
        aggregate_targets(SMALL_SAMPLE_SETTINGS)
    params:
        config_dir="config",
        experiment_file=SMALL_SAMPLE_SETTINGS["experiment_file"],
        results_dir=SMALL_SAMPLE_SETTINGS["output_root"],
        out_dir=f"{SMALL_SAMPLE_SETTINGS['output_root']}/aggregated",
    shell:
        "python scripts/aggregate_results.py --config-dir {params.config_dir} --experiment-file {params.experiment_file} "
        "--results-dir {params.results_dir} --out-dir {params.out_dir} && "
        "python scripts/per_dataset_mae_table.py --config-dir {params.config_dir} --experiment-file {params.experiment_file} "
        "--input {params.out_dir}/per_dataset.parquet --metric AE --output {params.out_dir}/per_dataset_mae_table.csv && "
        "python scripts/per_dataset_mae_table.py --config-dir {params.config_dir} --experiment-file {params.experiment_file} "
        "--input {params.out_dir}/per_dataset.parquet --metric RAE --output {params.out_dir}/per_dataset_mrae_table.csv && "
        "python scripts/per_dataset_mae_table.py --config-dir {params.config_dir} --experiment-file {params.experiment_file} "
        "--input {params.out_dir}/per_dataset.parquet --metric KLD --output {params.out_dir}/per_dataset_kld_table.csv"


rule comparison_plots:
    input:
        lambda wildcards: plot_raw_inputs(DEFAULT_SETTINGS, wildcards)
    output:
        f"{DEFAULT_SETTINGS['output_root']}/plots/{{evaluation}}/{{dataset}}.pdf"
    params:
        config_dir="config",
        experiment_file=DEFAULT_SETTINGS["experiment_file"],
        out_dir=f"{DEFAULT_SETTINGS['output_root']}/plots",
        split_seed=PLOT_SPLIT_SEED,
        app_seed=PLOT_APP_SEED,
    shell:
        "python scripts/comparison_plots.py "
        "--config-dir {params.config_dir} "
        "--experiment-file {params.experiment_file} "
        "--out-dir {params.out_dir} "
        "--evaluations {wildcards.evaluation} "
        "--datasets {wildcards.dataset} "
        "--split-seed {params.split_seed} "
        "--app-seed {params.app_seed} "
        "--lazy --dry"


rule small_sample_comparison_plots:
    input:
        lambda wildcards: plot_raw_inputs(SMALL_SAMPLE_SETTINGS, wildcards)
    output:
        f"{SMALL_SAMPLE_SETTINGS['output_root']}/plots/{{evaluation}}/{{dataset}}.pdf"
    params:
        config_dir="config",
        experiment_file=SMALL_SAMPLE_SETTINGS["experiment_file"],
        out_dir=f"{SMALL_SAMPLE_SETTINGS['output_root']}/plots",
        split_seed=PLOT_SPLIT_SEED,
        app_seed=PLOT_APP_SEED,
    shell:
        "python scripts/comparison_plots.py "
        "--config-dir {params.config_dir} "
        "--experiment-file {params.experiment_file} "
        "--out-dir {params.out_dir} "
        "--evaluations {wildcards.evaluation} "
        "--datasets {wildcards.dataset} "
        "--split-seed {params.split_seed} "
        "--app-seed {params.app_seed} "
        "--lazy --dry"


rule export_environment:
    output:
        f"{DEFAULT_SETTINGS['output_root']}/reports/environment.json"
    params:
        config_dir="config",
        experiment_file=DEFAULT_SETTINGS["experiment_file"],
    shell:
        "python scripts/export_environment.py --config-dir {params.config_dir} "
        "--experiment-file {params.experiment_file} --output {output}"


rule export_small_sample_environment:
    output:
        f"{SMALL_SAMPLE_SETTINGS['output_root']}/reports/environment.json"
    params:
        config_dir="config",
        experiment_file=SMALL_SAMPLE_SETTINGS["experiment_file"],
    shell:
        "python scripts/export_environment.py --config-dir {params.config_dir} "
        "--experiment-file {params.experiment_file} --output {output}"
