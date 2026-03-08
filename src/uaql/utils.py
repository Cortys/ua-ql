from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def git_commit_hash(repo_path: str | Path) -> str:
    cmd = ["git", "-C", str(repo_path), "rev-parse", "HEAD"]
    try:
        return subprocess.check_output(cmd, text=True).strip()
    except Exception:
        return "unknown"


def json_dumps_sorted(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)
