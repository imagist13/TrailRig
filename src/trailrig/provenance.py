"""Reproducibility metadata attached to every run."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from trailrig import __version__


def _git(*args: str, cwd: Path) -> str | None:
    try:
        process = subprocess.run(
            ("git", *args),
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return process.stdout.strip()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_provenance(
    *,
    project_root: Path,
    task_file: Path,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "trailrig_version": __version__,
        "python_version": sys.version,
        "platform": platform.platform(),
        "git_commit": _git("rev-parse", "HEAD", cwd=project_root),
        "git_dirty": bool(_git("status", "--porcelain", cwd=project_root)),
        "task_file": str(task_file),
        "task_sha256": file_sha256(task_file),
        "extra": extra or {},
    }
