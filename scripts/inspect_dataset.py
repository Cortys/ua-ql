from __future__ import annotations

import argparse
import json

from uaql.config import load_config_dir
from uaql.datasets import load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect one dataset split")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--experiment-file", default="experiment.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split-seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config_dir(args.config_dir, experiment_file=args.experiment_file)
    bundle = load_dataset(args.dataset, split_seed=args.split_seed, config=cfg.resolved)
    report = {
        "metadata": bundle.metadata,
        "feature_metadata": bundle.feature_metadata,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
