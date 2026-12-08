"""Load developer-provided Python extension objects."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

from trailrig.errors import ConfigurationError


def load_plugin(spec: str, *, project_root: Path) -> Any:
    """Instantiate ``module:attribute`` after adding the project to ``sys.path``."""
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ConfigurationError(f"plugin class must use module:Class syntax, got {spec!r}")
    root = str(project_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise ConfigurationError(
            f"cannot import plugin module {module_name!r}: {type(exc).__name__}: {exc}"
        ) from exc
    value: Any = module
    for part in attribute.split("."):
        try:
            value = getattr(value, part)
        except AttributeError as exc:
            raise ConfigurationError(
                f"plugin attribute {attribute!r} was not found in {module_name!r}"
            ) from exc
    if not callable(value):
        raise ConfigurationError(f"plugin {spec!r} must name a class or callable")
    try:
        return value()
    except Exception as exc:
        raise ConfigurationError(
            f"cannot initialize plugin {spec!r}: {type(exc).__name__}: {exc}"
        ) from exc
