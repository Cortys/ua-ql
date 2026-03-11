from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_export_environment_contains_reproducibility_fields(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    out = tmp_path / "environment.json"

    cmd = [
        sys.executable,
        "scripts/export_environment.py",
        "--output",
        str(out),
        "--config-dir",
        "config",
    ]
    subprocess.run(cmd, cwd=repo_root, check=True)

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "git" in payload
    assert "uv_lock_sha256" in payload
    assert "config_hashes" in payload
    assert "config_snapshot" in payload
    assert "packages" in payload
    assert "repo" in payload["git"]
    assert "quapy" in payload["git"]
