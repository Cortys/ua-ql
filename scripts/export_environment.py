from __future__ import annotations

import argparse
import platform
from importlib.metadata import distributions
from pathlib import Path

from uaql.utils import git_commit_hash, json_dumps_sorted, utc_timestamp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export environment metadata")
    parser.add_argument("--output", default="results/reports/environment.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    pkgs = {dist.metadata["Name"]: dist.version for dist in distributions() if dist.metadata.get("Name")}
    payload = {
        "timestamp": utc_timestamp(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git": {
            "repo": git_commit_hash(repo_root),
            "quapy": git_commit_hash(repo_root / "libs" / "quapy"),
        },
        "packages": dict(sorted(pkgs.items())),
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json_dumps_sorted(payload), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
