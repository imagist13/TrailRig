"""Launch external harnesses with a TrailRig model gateway."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from collections.abc import Mapping
from pathlib import Path

from trailrig.contracts import Task, to_jsonable
from trailrig.external.contracts import HarnessRun, HarnessSpec
from trailrig.gateway.server import ModelGateway

SAFE_ENV_KEYS = {
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "SYSTEMDRIVE",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "PROCESSOR_IDENTIFIER",
    "LANG",
    "LC_ALL",
}


def build_docker_command(
    *,
    workspace: Path,
    env: Mapping[str, str],
    image: str,
    command: tuple[str, ...],
) -> tuple[str, ...]:
    """Build a single-workspace non-privileged Docker invocation."""
    docker = shutil.which("docker")
    if not docker:
        raise FileNotFoundError("docker executable was not found")
    args: list[str] = [
        docker,
        "run",
        "--rm",
        "--init",
        "--add-host",
        "host.docker.internal:host-gateway",
        "--mount",
        f"type=bind,source={workspace},target=/workspace",
        "--workdir",
        "/workspace",
        "--pids-limit",
        "256",
        "--memory",
        "2g",
        "--cpus",
        "2",
    ]
    for key, value in sorted(env.items()):
        args.extend(("-e", f"{key}={value}"))
    args.extend((image, *command))
    return tuple(args)


def _safe_json(path: Path) -> Mapping[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def task_for_harness(task: Task) -> Task:
    """Remove verifier-only payload before exposing a task to the harness."""
    visible_payload = dict(task.payload)
    verification = visible_payload.pop("verification", None)
    del verification
    return Task(
        id=task.id,
        instruction=task.instruction,
        payload=visible_payload,
        metadata=dict(task.metadata),
        seed=task.seed,
    )


class LocalHarnessRunner:
    """Run a harness command in an isolated workspace.

    This is process isolation, not a security sandbox. Production harness
    execution should use the containerized runtime in the next milestone.
    """

    def __init__(
        self,
        *,
        gateway: ModelGateway,
        spec: HarnessSpec,
        output_dir: Path,
        model: str,
    ) -> None:
        self.gateway = gateway
        self.spec = spec
        self.output_dir = output_dir
        self.model = model

    def run(
        self,
        task: Task,
        *,
        group_id: str,
        sample_index: int,
    ) -> HarnessRun:
        session_id = uuid.uuid4().hex
        session_dir = self.output_dir / session_id
        workspace = session_dir / "workspace"
        workspace.mkdir(parents=True)
        fixture = task.payload.get("fixture")
        if isinstance(fixture, str) and fixture:
            fixture_path = Path(fixture).resolve()
            if fixture_path.is_dir():
                shutil.copytree(fixture_path, workspace, dirs_exist_ok=True)

        stdout_path = session_dir / "stdout.log"
        stderr_path = session_dir / "stderr.log"
        result_path = workspace / self.spec.result_file
        run = HarnessRun.create(
            task=task,
            group_id=group_id,
            sample_index=sample_index,
            harness_name=self.spec.name,
            model_version=self.model,
            workspace=str(workspace),
            stdout_path=str(stdout_path),
            stderr_path=str(stderr_path),
        )
        harness_task = task_for_harness(task)
        task_path = workspace / "trailrig_task.json"
        task_path.write_text(
            json.dumps(to_jsonable(harness_task), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        self.gateway.begin_session(session_id, task.id, group_id)
        env = {key: value for key, value in os.environ.items() if key.upper() in SAFE_ENV_KEYS}
        source_root = str(Path(__file__).resolve().parents[2])
        existing_pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            f"{source_root}{os.pathsep}{existing_pythonpath}"
            if existing_pythonpath
            else source_root
        )
        runtime_tmp = session_dir / "tmp"
        runtime_tmp.mkdir(parents=True, exist_ok=True)
        env["TEMP"] = str(runtime_tmp)
        env["TMP"] = str(runtime_tmp)
        env.update(self.spec.env)
        env.update(
            {
                "TRAILRIG_SESSION_ID": session_id,
                "TRAILRIG_RUN_ID": run.id,
                "TRAILRIG_TASK_ID": task.id,
                "TRAILRIG_TASK_INSTRUCTION": task.instruction,
                "TRAILRIG_TASK_JSON": json.dumps(
                    to_jsonable(harness_task),
                    ensure_ascii=False,
                ),
                "TRAILRIG_WORKSPACE": str(workspace),
                "TRAILRIG_RESULT_FILE": str(result_path),
                "TRAILRIG_MODEL": self.model,
                "OPENAI_BASE_URL": self.gateway.base_url,
                "OPENAI_API_KEY": self.gateway.access_token,
                # Anthropic clients append /v1/messages to the base URL and
                # cannot set custom headers, so the key doubles as the session.
                "ANTHROPIC_BASE_URL": self.gateway.root_url,
                "ANTHROPIC_API_KEY": session_id,
                "ANTHROPIC_MODEL": self.model,
            }
        )
        execution_command = self.spec.command
        execution_cwd = workspace
        if self.spec.container_image:
            try:
                workspace.chmod(0o777)
            except OSError:
                pass
            for key in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL"):
                env[key] = env[key].replace("127.0.0.1", "host.docker.internal")
            env["TRAILRIG_WORKSPACE"] = "/workspace"
            env["TRAILRIG_RESULT_FILE"] = f"/workspace/{self.spec.result_file}"
            env["TMPDIR"] = "/tmp"
            container_env = {
                key: value
                for key, value in env.items()
                if key.startswith(("TRAILRIG_", "OPENAI_", "ANTHROPIC_"))
                or key in {"LANG", "LC_ALL", "TMPDIR"}
            }
            execution_command = build_docker_command(
                workspace=workspace,
                env=container_env,
                image=self.spec.container_image,
                command=self.spec.command,
            )
            execution_cwd = Path.cwd()

        error: str | None = None
        timed_out = False
        exit_code: int | None = None
        try:
            process = subprocess.run(
                execution_command,
                cwd=execution_cwd,
                env=env if not self.spec.container_image else None,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.spec.timeout_seconds,
                check=False,
            )
            stdout = process.stdout
            stderr = process.stderr
            exit_code = process.returncode
            if exit_code != 0:
                error = f"harness_exit_{exit_code}"
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            timed_out = True
            error = "timeout"
        except Exception as exc:
            stdout = ""
            stderr = ""
            error = f"{type(exc).__name__}: {exc}"

        limited = self.gateway.session_limited(session_id)
        exchanges = self.gateway.exchanges(session_id)
        self.gateway.end_session(session_id)
        stdout_path.write_text(stdout, encoding="utf-8")
        stderr_path.write_text(stderr, encoding="utf-8")
        result = _safe_json(result_path)
        if exit_code == 0 and not result:
            error = "missing_harness_result"
        if limited:
            run.metadata = {"limited": True}
        run.finish(
            exit_code=exit_code,
            timed_out=timed_out,
            exchanges=exchanges,
            error=error,
            result=result,
        )
        return run
