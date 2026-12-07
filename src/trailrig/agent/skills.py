"""Load the framework's portable Agent Skills into harness sessions.

Skills live under ``.agent/skills/<name>/`` at the project root and follow the
`Agent Skills specification <https://agentskills.io/specification>`_: each
skill is a directory with a ``SKILL.md`` carrying ``name`` and ``description``
frontmatter, plus optional supporting files.

Recipes copy the loaded files into the location each harness discovers:

- Pi: ``.agents/skills/`` in the workspace (project-level discovery).
- Claude Code: ``$CLAUDE_CONFIG_DIR/skills/``.
- Codex: ``$HOME/.agents/skills/`` (the recipe points HOME at the workspace).

Skills are injected as LaunchPlan files, so the Go worker writes them into the
host workspace before the bind mount; no runtime change is needed.
"""

from __future__ import annotations

import re
from pathlib import Path

SKILLS_PATH = Path(".agent") / "skills"
MANIFEST = "SKILL.md"
MAX_SKILL_BYTES = 1 << 20

_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_FRONTMATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)


def load_skills(root: Path) -> dict[str, str]:
    """Return ``<skill>/<relative>`` to file content for every skill under root.

    A missing root yields an empty mapping; a malformed skill raises
    ``ValueError`` so the failure surfaces when the session starts instead of
    silently running the harness without instructions.
    """
    if not root.exists():
        return {}
    if not root.is_dir():
        raise ValueError(f"skills path is not a directory: {root}")

    files: dict[str, str] = {}
    for skill_dir in sorted(root.iterdir(), key=lambda path: path.name):
        if not skill_dir.is_dir() or skill_dir.name.startswith("."):
            continue
        manifest = skill_dir / MANIFEST
        if not manifest.is_file():
            raise ValueError(f"skill {skill_dir.name!r} has no {MANIFEST}")
        text = _read_text(manifest, skill_dir.name)
        name, description = _frontmatter(text, manifest)
        if name != skill_dir.name:
            raise ValueError(
                f"skill {skill_dir.name!r} declares name {name!r}; "
                "the directory and frontmatter name must match"
            )
        if not description:
            raise ValueError(f"skill {skill_dir.name!r} has an empty description")
        for path in sorted(skill_dir.rglob("*")):
            if not path.is_file() or _is_hidden(path, skill_dir):
                continue
            if not path.resolve().is_relative_to(skill_dir.resolve()):
                raise ValueError(f"skill file escapes {skill_dir}: {path}")
            relative = path.relative_to(skill_dir).as_posix()
            files[f"{skill_dir.name}/{relative}"] = _read_text(path, skill_dir.name)
    return files


def _is_hidden(path: Path, root: Path) -> bool:
    return any(part.startswith(".") for part in path.relative_to(root).parts)


def _read_text(path: Path, skill: str) -> str:
    size = path.stat().st_size
    if size > MAX_SKILL_BYTES:
        raise ValueError(f"skill {skill!r} file {path.name} exceeds {MAX_SKILL_BYTES} bytes")
    return path.read_text(encoding="utf-8")


def _frontmatter(text: str, manifest: Path) -> tuple[str, str]:
    match = _FRONTMATTER.match(text)
    if match is None:
        raise ValueError(f"{manifest} must start with --- frontmatter")
    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition(":")
        if not separator:
            raise ValueError(f"{manifest} has a malformed frontmatter line: {line!r}")
        fields[key.strip()] = value.strip().strip("'\"")

    name = fields.get("name", "")
    description = fields.get("description", "")
    if not _NAME.match(name):
        raise ValueError(f"{manifest} name {name!r} must be lowercase kebab-case")
    if len(description) > 1024:
        raise ValueError(f"{manifest} description exceeds 1024 characters")
    return name, description
