from __future__ import annotations

import argparse
import platform
import sys
from importlib.metadata import distributions
from pathlib import Path

import yaml

from uaql.utils import file_sha256, git_commit_hash, git_is_dirty, json_dumps_sorted, utc_timestamp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export environment metadata")
    parser.add_argument("--output", default="results/reports/environment.json")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--experiment-file", default="experiment.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    config_dir = repo_root / args.config_dir
    uv_lock = repo_root / "uv.lock"

    pkgs = {dist.metadata["Name"]: dist.version for dist in distributions() if dist.metadata.get("Name")}
    config_files = sorted(config_dir.glob("*.yaml"))
    config_hashes = {path.name: file_sha256(path) for path in config_files}
    config_content = {}
    for path in config_files:
        with path.open("r", encoding="utf-8") as handle:
            config_content[path.name] = yaml.safe_load(handle) or {}

    payload = {
        "timestamp": utc_timestamp(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "git": {
            "repo": git_commit_hash(repo_root),
            "quapy": git_commit_hash(repo_root / "libs" / "quapy"),
            "repo_dirty": git_is_dirty(repo_root),
            "quapy_dirty": git_is_dirty(repo_root / "libs" / "quapy"),
        },
        "uv_lock_sha256": file_sha256(uv_lock) if uv_lock.exists() else None,
        "selected_experiment_file": args.experiment_file,
        "config_hashes": config_hashes,
        "config_snapshot": config_content,
        "packages": dict(sorted(pkgs.items())),
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json_dumps_sorted(payload), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
