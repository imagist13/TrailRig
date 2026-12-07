"""Run an eval grader inside the Go sandbox runtime instead of Docker.

The runtime already gives every harness an empty rootfs, a read-only host
toolchain, cgroup limits and an optional empty network namespace. Graders use
the same primitives through ``trailrig-sandbox run`` so untrusted model code
is graded without a container daemon: the workspace is mounted read-only,
``network`` is ``none`` and a memory cap applies.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from trailrig.toolchain import symlink_component_parents

SANDBOX_BINARY_ENV = "TRAILRIG_SANDBOX_BIN"
HOST_TOOLCHAIN_PATHS = ("/bin", "/sbin", "/usr", "/lib", "/lib64", "/lib32", "/etc")
DEFAULT_PATH = "/usr/local/bin:/usr/bin:/bin"
DEFAULT_MEMORY_BYTES = 512 << 20
GRADER_CONTAINER_PATH = "/workspace/.trailrig_grade.py"


def locate_sandbox_binary(configured: str | None = None) -> str:
    """Find the sandbox CLI: explicit path, env override, PATH, then ``go/bin``."""
    value = configured or os.environ.get(SANDBOX_BINARY_ENV)
    if value:
        path = Path(value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"trailrig-sandbox binary does not exist: {path}")
        return str(path)
    found = shutil.which("trailrig-sandbox")
    if found:
        return found
    binary_dir = Path(__file__).resolve().parents[3] / "go" / "bin"
    for name in ("trailrig-sandbox", "trailrig-sandbox.exe"):
        candidate = binary_dir / name
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        "trailrig-sandbox was not found; build it with "
        "'go -C go build -o bin ./cmd/trailrig-sandbox' or set "
        f"{SANDBOX_BINARY_ENV}"
    )


def build_eval_spec(
    *,
    workspace: Path,
    command: tuple[str, ...],
    tmp_dir: Path,
    timeout_seconds: float,
    memory_bytes: int = DEFAULT_MEMORY_BYTES,
    pids: int = 64,
    cpu_quota: int = 100000,
    cpu_period: int = 100000,
    network: str = "none",
    readonly_workspace: bool = True,
) -> dict[str, Any]:
    """Return the ``trailrig-sandbox run`` spec for one grader execution."""
    resolved_workspace = workspace.resolve()
    return {
        "name": "eval-grader",
        "command": list(command),
        "workdir": "/workspace",
        "mounts": _eval_mounts(
            resolved_workspace,
            tmp_dir,
            readonly_workspace=readonly_workspace,
        ),
        "env": {"PATH": DEFAULT_PATH, "HOME": "/tmp", "TMPDIR": "/tmp"},
        "timeout_seconds": max(1, int(round(timeout_seconds))),
        "limits": {
            "memory_bytes": memory_bytes,
            "pids": pids,
            "cpu_quota": cpu_quota,
            "cpu_period": cpu_period,
        },
        "network": network,
    }


def run_eval_in_sandbox(
    *,
    sandbox_binary: str,
    workspace: Path,
    grader_path: Path,
    timeout_seconds: float,
    memory_bytes: int = DEFAULT_MEMORY_BYTES,
    network: str = "none",
    pids: int = 64,
    cpu_quota: int = 100000,
    cpu_period: int = 100000,
    readonly_workspace: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute ``grader_path`` inside the Go sandbox and map its result."""
    relative = grader_path.relative_to(workspace)
    command = (sys.executable, "-I", f"/workspace/{relative.as_posix()}")
    scratch = Path(tempfile.mkdtemp(prefix="trailrig-eval-"))
    rootfs = scratch / "rootfs"
    tmp_dir = scratch / "tmp"
    try:
        rootfs.mkdir()
        tmp_dir.mkdir()
        tmp_dir.chmod(0o1777)
        spec = build_eval_spec(
            workspace=workspace,
            command=command,
            tmp_dir=tmp_dir,
            timeout_seconds=timeout_seconds,
            memory_bytes=memory_bytes,
            network=network,
            pids=pids,
            cpu_quota=cpu_quota,
            cpu_period=cpu_period,
            readonly_workspace=readonly_workspace,
        )
        spec["rootfs"] = str(rootfs)
        return _invoke_sandbox(sandbox_binary, spec, timeout_seconds)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _invoke_sandbox(
    sandbox_binary: str,
    spec: dict[str, Any],
    timeout_seconds: float,
) -> subprocess.CompletedProcess[str]:
    command = (sandbox_binary, "run", "--spec", "-")
    try:
        completed = subprocess.run(
            command,
            input=json.dumps(spec),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds + 60,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise OSError(f"trailrig-sandbox did not exit: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()[-2000:]
        raise OSError(f"trailrig-sandbox exited with {completed.returncode}: {detail}")
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise OSError(f"trailrig-sandbox returned invalid JSON: {exc}") from exc
    if not isinstance(result, dict):
        raise OSError("trailrig-sandbox result must be an object")
    if result.get("timed_out"):
        raise subprocess.TimeoutExpired("trailrig-sandbox", timeout_seconds)
    exit_code = result.get("exit_code")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        raise OSError("trailrig-sandbox result has no integer exit_code")
    return subprocess.CompletedProcess(
        args=command,
        returncode=exit_code,
        stdout=str(result.get("stdout", "")),
        stderr=str(result.get("stderr", "")),
    )


def _eval_mounts(
    workspace: Path,
    tmp_dir: Path,
    *,
    readonly_workspace: bool,
) -> list[dict[str, Any]]:
    """Bind the host toolchain read-only, the workspace read-only and a private /tmp."""
    candidates: list[Path] = []
    if os.name == "posix":
        candidates.extend(Path(path) for path in HOST_TOOLCHAIN_PATHS if Path(path).is_dir())
    for prefix in (sys.prefix, sys.base_prefix):
        path = Path(prefix)
        if path.is_dir():
            candidates.append(path)
    executable = Path(sys.executable)
    if executable.parent.is_dir():
        candidates.append(executable.parent)
    # uv and other version managers place the interpreter behind a symlink
    # whose intermediate components must exist inside the empty rootfs.
    candidates.extend(symlink_component_parents(executable))

    unique: list[Path] = []
    for candidate in sorted(candidates, key=lambda path: len(path.parts)):
        if any(candidate == existing or _is_within(candidate, existing) for existing in unique):
            continue
        unique.append(candidate)

    mounts = [{"source": str(path), "target": str(path), "read_only": True} for path in unique]
    mounts.append(
        {
            "source": str(workspace),
            "target": "/workspace",
            "read_only": readonly_workspace,
        }
    )
    mounts.append({"source": str(tmp_dir), "target": "/tmp", "read_only": False})
    return mounts


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
    except ValueError:
        return False
    return True
