"""Host-toolchain path helpers shared by launch plans, recipes and eval sandboxes."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def read_link(path: Path) -> Path:
    """Read a symlink, normalizing Windows verbatim paths and relative targets."""
    target = os.readlink(path)
    if sys.platform == "win32" and target.startswith("\\\\?\\"):
        target = target[4:]
    result = Path(target)
    return result if result.is_absolute() else path.parent / result


def symlink_component_parents(path: Path) -> list[Path]:
    """Return directories holding symlinks met while resolving ``path``.

    Bind-mounting a symlink's target does not recreate intermediate symlinks
    in its path, so the directories that hold those links must be mounted as
    well for the kernel to resolve them inside the empty rootfs.
    """
    parents: list[Path] = []
    pending = [path]
    seen: set[Path] = set()
    while pending:
        candidate = pending.pop()
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            if candidate.is_symlink():
                target = read_link(candidate)
                pending.append(target)
                candidate = target
        except OSError:
            continue
        current = Path(candidate.anchor)
        for part in candidate.parts[1:]:
            current = current / part
            try:
                if current.is_symlink():
                    parents.append(current.parent)
            except OSError:
                continue
    return parents
