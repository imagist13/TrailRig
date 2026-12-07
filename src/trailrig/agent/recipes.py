"""Harness-specific launch recipe fragments for the Go sandbox.

A recipe fills in the parts of a ``LaunchPlan`` that depend on the harness
toolchain rather than the task: environment defaults, read-only mounts for
host tools, generated agent configuration and early validation. Task semantics,
gateway wiring and scoring stay in the sidecar.

Recipes are selected explicitly with ``harness.recipe``. Supported recipes:

``pi``
    Pins the Pi bundle and its Node runtime; injects offline/telemetry env.
``claude_code``
    Requires the ``claude`` CLI, isolates its config directory, disables
    non-essential traffic, and points it at the model gateway through the
    ``ANTHROPIC_BASE_URL``/``ANTHROPIC_API_KEY`` variables the plan already
    sets (the session id is the Anthropic API key).
``codex``
    Requires the ``codex`` CLI and writes a ``CODEX_HOME`` config that uses the
    gateway as a chat-completions provider. Codex authenticates with the
    session id through ``TRAILRIG_SESSION_ID`` so the gateway can trace every
    request back to the right session.

All recipes currently require host-toolchain mode: they mount the CLI from
the host and reject image mode instead of guessing where an image keeps it.

Skills loaded from ``.agent/skills`` (see :mod:`trailrig.agent.skills`) are
added to the discovery path of each harness: the workspace ``.agents/skills``
for Pi, ``$CLAUDE_CONFIG_DIR/skills`` for Claude Code and
``$HOME/.agents/skills`` for Codex.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from trailrig.integrations.pi import locate_pi_cli
from trailrig.toolchain import symlink_component_parents

PI_RECIPE = "pi"
CLAUDE_CODE_RECIPE = "claude_code"
CODEX_RECIPE = "codex"
RECIPES = frozenset({PI_RECIPE, CLAUDE_CODE_RECIPE, CODEX_RECIPE})

CLAUDE_CONFIG_TARGET = "/workspace/.trailrig/claude"
CODEX_HOME_TARGET = "/workspace/.trailrig/codex"
CODEX_SKILLS_HOME = "/workspace/.trailrig/codex-home"
PI_SKILLS_TARGET = "/workspace/.agents/skills"


def apply_recipe(
    name: str,
    *,
    image_mode: bool,
    gateway_url: str | None = None,
    model: str | None = None,
    skill_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Return ``env``/``mounts``/``files`` fragments for a named recipe.

    ``skill_files`` maps ``<skill>/<relative path>`` to content; the recipe
    places them where its harness discovers Agent Skills.
    """
    if name == PI_RECIPE:
        return _pi_recipe(image_mode=image_mode, skill_files=skill_files)
    if name == CLAUDE_CODE_RECIPE:
        return _claude_code_recipe(image_mode=image_mode, skill_files=skill_files)
    if name == CODEX_RECIPE:
        return _codex_recipe(
            image_mode=image_mode,
            gateway_url=gateway_url,
            model=model,
            skill_files=skill_files,
        )
    raise ValueError(f"unknown harness recipe: {name!r} (known: {', '.join(sorted(RECIPES))})")


def _pi_recipe(*, image_mode: bool, skill_files: dict[str, str] | None) -> dict[str, Any]:
    _require_host_toolchain(PI_RECIPE, image_mode)
    try:
        cli = locate_pi_cli()
    except FileNotFoundError as exc:
        raise ValueError(str(exc)) from exc

    mounts = _tool_mounts(cli[0])
    return {
        "env": {
            "PI_OFFLINE": "1",
            "PI_TELEMETRY": "0",
        },
        "mounts": mounts,
        "files": _skill_files(skill_files, PI_SKILLS_TARGET),
    }


def _claude_code_recipe(*, image_mode: bool, skill_files: dict[str, str] | None) -> dict[str, Any]:
    _require_host_toolchain(CLAUDE_CODE_RECIPE, image_mode)
    executable = _locate_cli(CLAUDE_CODE_RECIPE, "claude")
    # Keep the agent's own config out of HOME so host settings (or state from
    # another session) never leak in; the workspace is per-episode.
    settings = (
        json.dumps(
            {
                "permissions": {"defaultMode": "acceptEdits"},
                "includeCoAuthoredBy": False,
                "enableAllProjectMcpServers": False,
            },
            indent=2,
        )
        + "\n"
    )
    return {
        "env": {
            "CLAUDE_CONFIG_DIR": CLAUDE_CONFIG_TARGET,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",
            "DISABLE_AUTOUPDATER": "1",
            "DISABLE_ERROR_REPORTING": "1",
            "DISABLE_TELEMETRY": "1",
        },
        "mounts": _tool_mounts(executable),
        "files": {
            f"{CLAUDE_CONFIG_TARGET}/settings.json": settings,
            **_skill_files(skill_files, f"{CLAUDE_CONFIG_TARGET}/skills"),
        },
    }


def _codex_recipe(
    *,
    image_mode: bool,
    gateway_url: str | None,
    model: str | None,
    skill_files: dict[str, str] | None,
) -> dict[str, Any]:
    _require_host_toolchain(CODEX_RECIPE, image_mode)
    executable = _locate_cli(CODEX_RECIPE, "codex")
    if not gateway_url:
        raise ValueError("the codex recipe requires the model gateway URL")
    config = (
        f"model = {_toml_string(model or 'trailrig-model')}\n"
        'model_provider = "trailrig"\n'
        'approval_policy = "never"\n'
        'sandbox_mode = "danger-full-access"\n'
        "\n[model_providers.trailrig]\n"
        'name = "TrailRig"\n'
        f"base_url = {_toml_string(gateway_url)}\n"
        'env_key = "TRAILRIG_SESSION_ID"\n'
        'wire_api = "responses"\n'
    )
    return {
        "env": {"CODEX_HOME": CODEX_HOME_TARGET, "HOME": CODEX_SKILLS_HOME},
        "mounts": _tool_mounts(executable),
        "files": {
            f"{CODEX_HOME_TARGET}/config.toml": config,
            **_skill_files(skill_files, f"{CODEX_SKILLS_HOME}/.agents/skills"),
        },
    }


def _skill_files(files: dict[str, str] | None, target: str) -> dict[str, str]:
    if not files:
        return {}
    return {f"{target}/{relative}": content for relative, content in files.items()}


def _require_host_toolchain(name: str, image_mode: bool) -> None:
    if image_mode:
        raise ValueError(
            f"the {name} recipe currently supports host-toolchain mode; "
            "run the harness inside a harness image by keeping harness.recipe unset"
        )


def _locate_cli(recipe: str, executable: str) -> str:
    path = shutil.which(executable)
    if path is None:
        raise ValueError(f"harness recipe {recipe!r} requires the {executable!r} CLI on PATH")
    return path


def _toml_string(value: str) -> str:
    # JSON basic strings are valid TOML basic strings for the paths and model
    # names these recipes carry.
    return json.dumps(value)


def _tool_mounts(executable: str) -> list[dict[str, Any]]:
    """Mount the Node toolchain when it lives outside the toolchain binds.

    /usr and friends are already mounted in host-toolchain mode; this covers
    Node installed under /opt or a user-level version manager.
    """
    path = shutil.which(executable) or executable
    if os.sep not in path:
        return []
    node = Path(path).resolve()
    if not node.is_file():
        return []
    mount_paths: list[Path] = []
    if node.parent.is_dir():
        mount_paths.append(node.parent)
    mount_paths.extend(symlink_component_parents(Path(path)))
    mounts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for mount_path in mount_paths:
        target = str(mount_path)
        if target in seen:
            continue
        seen.add(target)
        mounts.append({"source": target, "target": target, "read_only": True})
    return mounts
