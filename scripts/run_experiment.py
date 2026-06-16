from __future__ import annotations

import argparse

from uaql.experiment import run_single_job


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one quantification experiment job")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--experiment-file", default="experiment.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--split-seed", type=int, required=True)
    parser.add_argument("--app-seed", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = run_single_job(
        config_dir=args.config_dir,
        dataset=args.dataset,
        method=args.method,
        split_seed=args.split_seed,
        app_seed=args.app_seed,
        experiment_file=args.experiment_file,
    )
    print(out)


if __name__ == "__main__":
    main()
