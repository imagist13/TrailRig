"""Build Go sandbox launch plans from an external harness configuration.

The Go worker treats a plan as opaque policy: it knows only an image (or an
empty rootfs), a command, environment variables, mounts, injected files and a
timeout. Task semantics, gateway URLs and reward logic stay in Python.

Two modes are supported:

``image``
    ``harness.container_image`` is set. The worker pulls the image with its
    local image store and executes the command inside that rootfs. The
    workspace and a writable ``/tmp`` come from the overlay; no host
    toolchain is exposed.

``host-toolchain``
    No image is configured. The rootfs is empty, so the plan binds the host
    toolchain (``/bin``, ``/usr``, the active Python installation and the
    project tree) read-only at their original paths and gives the harness a
    private writable ``/tmp``. This mirrors ``LocalHarnessRunner`` without
    Docker and is the M1 path for dependency-light harnesses.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

from trailrig.agent.recipes import apply_recipe
from trailrig.agent.skills import SKILLS_PATH, load_skills
from trailrig.contracts import Task, to_jsonable
from trailrig.external.config import ExternalConfig
from trailrig.external.runner import task_for_harness
from trailrig.toolchain import symlink_component_parents

if TYPE_CHECKING:
    from trailrig.gateway.server import ModelGateway

HOST_TOOLCHAIN_PATHS = ("/bin", "/sbin", "/usr", "/lib", "/lib64", "/lib32", "/etc")
PYTHON_EXECUTABLES = frozenset({"python", "python3"})
RESULT_FILE_TARGET = "/workspace/{relative}"
BRIDGE_GATEWAY = "10.213.0.1"


def build_launch_plan(
    config: ExternalConfig,
    *,
    task: Task,
    session_id: str,
    run_id: str,
    gateway: ModelGateway,
    workspace: Path,
) -> dict[str, Any]:
    """Return the JSON-compatible ``LaunchPlan`` for one harness attempt."""
    result_file = validate_result_file(config.harness.result_file)
    image = config.harness.container_image or ""
    project_root = Path(config.task_file).parent.parent.resolve()
    command = tuple(config.harness.command)
    recipe = (
        apply_recipe(
            config.harness.recipe,
            image_mode=bool(image),
            gateway_url=gateway.base_url if not image else None,
            model=config.model,
            skill_files=load_skills(project_root / SKILLS_PATH),
        )
        if config.harness.recipe
        else None
    )
    if image:
        execution_command = command
        mounts: list[dict[str, Any]] = []
    else:
        execution_command = _resolve_host_command(command)
        mounts = _host_toolchain_mounts(
            project_root,
            workspace.parent / "tmp",
            executable=Path(execution_command[0]),
        )
    if recipe:
        mounts = _merge_mounts(mounts, recipe["mounts"])

    harness_task = task_for_harness(task)
    task_harness_files = _task_harness_files(task)
    visible_payload = dict(harness_task.payload)
    visible_payload.pop("harness_files", None)
    harness_task = Task(
        id=harness_task.id,
        instruction=harness_task.instruction,
        payload=visible_payload,
        metadata=harness_task.metadata,
        seed=harness_task.seed,
    )
    task_json = json.dumps(to_jsonable(harness_task), ensure_ascii=False, indent=2) + "\n"
    plan: dict[str, Any] = {
        "name": f"{config.harness.name}-{session_id[:8]}",
        "command": list(execution_command),
        "env": _harness_environment(
            config,
            task=task,
            harness_task=harness_task,
            task_json=task_json,
            session_id=session_id,
            run_id=run_id,
            gateway=gateway,
            result_file=result_file,
            image_mode=bool(image),
            extra_env=recipe["env"] if recipe else None,
        ),
        "workdir": "/workspace",
        "mounts": mounts,
        "files": {
            **task_harness_files,
            "/workspace/trailrig_task.json": task_json,
            **((recipe or {}).get("files") or {}),
        },
        "result_file": result_file,
        "timeout_seconds": max(1, int(round(config.harness.timeout_seconds))),
        "network": config.harness.network,
    }
    if image:
        plan["image"] = image

    fixture = task.payload.get("fixture")
    if isinstance(fixture, str) and fixture:
        fixture_path = Path(fixture).resolve()
        if not fixture_path.is_dir():
            raise ValueError(f"task fixture is not a directory: {fixture}")
        plan["fixture"] = str(fixture_path)
    return plan


def validate_result_file(value: str) -> str:
    """Validate the workspace-relative harness result path for the worker."""
    if not value:
        raise ValueError("harness.result_file must not be empty")
    if "\\" in value or "\x00" in value:
        raise ValueError("harness.result_file must use forward slashes")
    candidate = PurePosixPath(value)
    if candidate.is_absolute():
        raise ValueError("harness.result_file must be workspace-relative")
    if not candidate.parts or any(part in ("", ".", "..") for part in candidate.parts):
        raise ValueError("harness.result_file must not escape the workspace")
    return str(candidate)


def _resolve_host_command(command: tuple[str, ...]) -> tuple[str, ...]:
    """Resolve the harness executable against the host in host-toolchain mode."""
    if not command:
        raise ValueError("harness.command must not be empty")
    executable, *arguments = command
    if "/" in executable or "\\" in executable:
        return (executable, *arguments)
    if executable in PYTHON_EXECUTABLES:
        return (sys.executable, *arguments)
    resolved = shutil.which(executable)
    return (resolved or executable, *arguments)


def _host_toolchain_mounts(
    project_root: Path,
    tmp_dir: Path,
    *,
    executable: Path | None = None,
) -> list[dict[str, Any]]:
    """Bind the host toolchain read-only and give the harness a private ``/tmp``."""
    candidates: list[Path] = []
    if os.name == "posix":
        candidates.extend(Path(path) for path in HOST_TOOLCHAIN_PATHS if Path(path).is_dir())
    candidates.append(project_root)
    for prefix in (sys.prefix, sys.base_prefix):
        path = Path(prefix)
        if path.is_dir():
            candidates.append(path)
    python_dir = Path(sys.executable).parent
    if python_dir.is_dir():
        candidates.append(python_dir)
    # A venv interpreter is often a symlink whose target contains symlinked
    # path components (uv: cpython-3.12-<triple> -> cpython-3.12.16-<triple>).
    # Mounting only the resolved directory leaves the intermediate link
    # absent inside the empty rootfs, so exec fails with ENOENT.
    if executable is not None:
        if executable.parent.is_dir():
            candidates.append(executable.parent)
        candidates.extend(symlink_component_parents(executable))

    # Drop duplicates and paths already covered by a shorter mount. Comparison
    # is lexical on purpose: /bin is a symlink to /usr/bin on merged-usr hosts
    # but still needs its own bind target inside an empty rootfs.
    unique: list[Path] = []
    for candidate in sorted(candidates, key=lambda path: len(path.parts)):
        if any(candidate == existing or _is_within(candidate, existing) for existing in unique):
            continue
        unique.append(candidate)

    # The Go runtime bind-mounts sources as-is and only chowns the workspace.
    # Create the private /tmp here and make it world-writable so a sandbox
    # running as an unprivileged user (user-namespace mode) can write to it.
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        tmp_dir.chmod(0o1777)
    except OSError:
        pass

    mounts = [{"source": str(path), "target": str(path), "read_only": True} for path in unique]
    mounts.append({"source": str(tmp_dir), "target": "/tmp", "read_only": False})
    return mounts


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
    except ValueError:
        return False
    return True


def _merge_mounts(*groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for mounts in groups:
        for mount in mounts:
            key = (str(mount.get("source", "")), str(mount.get("target", "")))
            if key in seen:
                continue
            seen.add(key)
            merged.append(mount)
    return merged


def _task_harness_files(task: Task) -> dict[str, str]:
    raw = task.payload.get("harness_files", {})
    if not isinstance(raw, Mapping):
        raise ValueError("payload.harness_files must be an object")
    files: dict[str, str] = {}
    for target, content in raw.items():
        target = str(target)
        if not target.startswith("/workspace/") or target == "/workspace/":
            raise ValueError("payload.harness_files targets must be under /workspace/")
        if not isinstance(content, str):
            raise ValueError("payload.harness_files values must be strings")
        files[target] = content
    return files


def _harness_environment(
    config: ExternalConfig,
    *,
    task: Task,
    harness_task: Task,
    task_json: str,
    session_id: str,
    run_id: str,
    gateway: ModelGateway,
    result_file: str,
    image_mode: bool,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Environment variables a harness receives, mirroring LocalHarnessRunner."""
    openai_base_url = gateway.base_url
    anthropic_base_url = gateway.root_url
    if config.harness.network == "bridge":
        openai_base_url = _bridge_url(openai_base_url)
        anthropic_base_url = _bridge_url(anthropic_base_url)
    environment = {
        "TRAILRIG_SESSION_ID": session_id,
        "TRAILRIG_RUN_ID": run_id,
        "TRAILRIG_TASK_ID": task.id,
        "TRAILRIG_TASK_INSTRUCTION": task.instruction,
        "TRAILRIG_TASK_JSON": json.dumps(to_jsonable(harness_task), ensure_ascii=False),
        "TRAILRIG_WORKSPACE": "/workspace",
        "TRAILRIG_RESULT_FILE": RESULT_FILE_TARGET.format(relative=result_file),
        "TRAILRIG_MODEL": config.model,
        "OPENAI_BASE_URL": openai_base_url,
        "OPENAI_API_KEY": gateway.access_token,
        # Anthropic clients append /v1/messages and cannot set custom headers,
        # so the session id itself is accepted as the API key.
        "ANTHROPIC_BASE_URL": anthropic_base_url,
        "ANTHROPIC_API_KEY": session_id,
        "ANTHROPIC_MODEL": config.model,
    }
    if not image_mode:
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        environment["HOME"] = "/tmp"
        environment["TMPDIR"] = "/tmp"
        environment["TEMP"] = "/tmp"
        environment["TMP"] = "/tmp"
    if extra_env:
        environment.update(extra_env)
    environment.update(config.harness.env)
    return environment


def _bridge_url(value: str) -> str:
    """Rewrite a host-local gateway URL to the bridge gateway address."""
    parsed = urlsplit(value)
    if not parsed.hostname or parsed.port is None:
        raise ValueError(f"model gateway URL must include a host and port: {value}")
    netloc = f"{BRIDGE_GATEWAY}:{parsed.port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
