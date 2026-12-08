from __future__ import annotations

import tomllib
from pathlib import Path

from trailrig import __version__

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_package_version_matches_project_metadata() -> None:
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

    assert __version__ == project["project"]["version"]
    assert f"`v{__version__}`" in readme
