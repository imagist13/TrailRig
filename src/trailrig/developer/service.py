"""Developer project scaffolding, diagnostics, local runs, and run inspection."""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import tempfile
from importlib import resources
from pathlib import Path
from typing import Any

from trailrig import __version__
from trailrig.developer.config import DEFAULT_CONFIG_NAME, DeveloperConfig
from trailrig.errors import ConfigurationError
from trailrig.external.contracts import ExternalHarnessEngine
from trailrig.external.factories import create_backend, create_reward
from trailrig.external.runner import LocalHarnessRunner
from trailrig.gateway.server import ModelGateway
from trailrig.provenance import collect_provenance
from trailrig.storage import RunStore
from trailrig.tasks import JsonTaskSource
from trailrig.tracking import build_metrics_sink
from trailrig.tracking.factory import prefixed


def init_project(target: str | Path, *, name: str | None = None) -> Path:
    """Create a self-contained developer project from packaged templates."""
    destination = Path(target).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ConfigurationError(f"target directory is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    project_name = name or destination.name
    if not project_name.strip():
        raise ConfigurationError("project name must be non-empty")

    template_root = resources.files("trailrig").joinpath("templates", "developer")
    if not template_root.is_dir():
        raise ConfigurationError("installed TrailRig package is missing developer templates")
    _copy_template_tree(
        template_root,
        destination,
        replacements={"__PROJECT_NAME__": project_name},
    )
    return destination


def _copy_template_tree(source: Any, destination: Path, *, replacements: dict[str, str]) -> None:
    for item in source.iterdir():
        if item.name == "__pycache__" or item.name.endswith((".pyc", ".pyo")):
            continue
        target_name = item.name.removesuffix(".tmpl")
        target = destination / target_name
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            _copy_template_tree(item, target, replacements=replacements)
            continue
        content = item.read_text(encoding="utf-8")
        for old, new in replacements.items():
            content = content.replace(old, new)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def doctor_payload(config_path: str | Path | None = None) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str, *, required: bool = True) -> None:
        checks.append(
            {
                "name": name,
                "ok": ok,
                "required": required,
                "detail": detail,
            }
        )

    add("python", sys.version_info >= (3, 11), platform.python_version())
    add(
        "templates",
        resources.files("trailrig").joinpath("templates", "developer").is_dir(),
        "installed developer templates",
    )
    try:
        import pytrio
    except ImportError:
        add("pytrio", True, "not installed (optional)", required=False)
    else:
        add("pytrio", True, str(getattr(pytrio, "__file__", "installed")), required=False)
    go = shutil.which("go")
    add("go", True, go or "not installed (optional)", required=False)
    add(
        "sandbox",
        platform.system() == "Linux",
        "Linux available" if platform.system() == "Linux" else "not available (optional)",
        required=False,
    )

    selected = Path(config_path) if config_path is not None else Path(DEFAULT_CONFIG_NAME)
    if selected.exists():
        try:
            config = DeveloperConfig.load(selected)
        except ConfigurationError as exc:
            add("config", False, str(exc))
        else:
            add("config", True, str(config.source_path))
            executable = config.harness.command[0]
            executable_path = Path(executable)
            available = executable_path.is_file() or shutil.which(executable) is not None
            add("harness command", available, executable)
            add("task file", config.task_file.is_file(), str(config.task_file))
            backend_kind = str(config.backend.get("kind"))
            add(
                "backend",
                backend_kind in ("scripted_counter", "pytrio", "python"),
                backend_kind,
            )
            if backend_kind == "python":
                from trailrig.plugins import load_plugin

                try:
                    load_plugin(
                        str(config.backend.get("class", "")),
                        project_root=config.project_root,
                    )
                except ConfigurationError as exc:
                    add("backend plugin", False, str(exc))
                else:
                    add("backend plugin", True, str(config.backend["class"]))
            if config.reward.get("kind") == "python":
                from trailrig.plugins import load_plugin

                try:
                    reward = load_plugin(
                        str(config.reward.get("class", "")),
                        project_root=config.project_root,
                    )
                except ConfigurationError as exc:
                    add("reward plugin", False, str(exc))
                else:
                    add(
                        "reward plugin",
                        callable(getattr(reward, "score", None)),
                        str(config.reward["class"]),
                    )
            runtime_mode = str(config.runtime.get("mode", "sandbox"))
            sandbox_ready = platform.system() == "Linux"
            runtime_source: Path | None = None
            if sandbox_ready:
                try:
                    runtime_source = _resolve_go_dir(config.project_root, config.runtime)
                except ConfigurationError:
                    runtime_source = None
                configured_bin = _resolve_runtime_directory(
                    config.project_root,
                    config.runtime.get("bin_dir"),
                    "TRAILRIG_BIN_DIR",
                )
                configured_binaries = configured_bin is not None and all(
                    (configured_bin / name).is_file() for name in ("trailrigd", "trailrig-worker")
                )
                path_binaries = all(
                    shutil.which(name) is not None for name in ("trailrigd", "trailrig-worker")
                )
                sandbox_ready = runtime_source is not None or configured_binaries or path_binaries
            add(
                "runtime",
                sandbox_ready or runtime_mode == "local",
                (
                    f"mode={runtime_mode}; sandbox ready"
                    if sandbox_ready
                    else f"mode={runtime_mode}; sandbox unavailable, `dev` remains available"
                ),
                required=False,
            )
    elif config_path is not None:
        add("config", False, f"configuration does not exist: {selected.resolve()}")
    else:
        add("config", True, "not found; run `trailrig init <directory>`", required=False)

    ok = all(check["ok"] for check in checks if check["required"])
    return {"ok": ok, "checks": checks}


def format_doctor(payload: dict[str, Any]) -> str:
    lines = ["TrailRig doctor"]
    for check in payload["checks"]:
        marker = "OK" if check["ok"] else ("FAIL" if check["required"] else "INFO")
        lines.append(f"[{marker}] {check['name']}: {check['detail']}")
    return "\n".join(lines)


def run_development(
    config_path: str | Path = DEFAULT_CONFIG_NAME,
    *,
    task_id: str | None = None,
    max_tasks: int | None = None,
) -> dict[str, object]:
    """Run a developer project through the unchanged-harness path."""
    developer = DeveloperConfig.load(Path(config_path))
    config = developer.to_external()
    limit = max_tasks if max_tasks is not None else (config.max_tasks or 1)
    if limit < 1:
        raise ConfigurationError("max_tasks must be positive")
    tasks = list(JsonTaskSource.from_file(config.task_file).tasks)
    if task_id is not None:
        tasks = [task for task in tasks if task.id == task_id]
        if not tasks:
            raise ConfigurationError(f"task id not found: {task_id}")
    tasks = tasks[:limit]
    if not tasks:
        raise ConfigurationError(f"no tasks found in {config.task_file}")

    backend, _ = create_backend(config, training=False)
    store = RunStore.create(config.output_dir, config.run_name)
    store.write_config(
        {
            **config.to_dict(),
            "developer_config": str(developer.source_path),
            "config_format": "yaml",
        }
    )
    store.write_json(
        "provenance.json",
        collect_provenance(
            project_root=developer.project_root,
            task_file=config.task_file,
            extra={"project": developer.name, "harness": config.harness.name},
        ),
    )
    with ModelGateway(backend, max_turns=config.harness.max_turns) as gateway:
        runner = LocalHarnessRunner(
            gateway=gateway,
            spec=config.harness,
            output_dir=store.run_dir / "harness_sessions",
            model=config.model,
        )
        rollout = ExternalHarnessEngine(runner, create_reward(config)).collect(
            tasks,
            group_size=config.group_size,
        )
    store.write_external_rollout(rollout)
    metrics = build_metrics_sink(
        store,
        tracking=config.tracking,
        run_config={
            "trailrig_version": __version__,
            "project": developer.name,
            "backend": config.backend,
            "harness": config.harness.name,
            "reward": config.reward,
        },
    )
    metrics.log(prefixed("dev", rollout.summary), step=0)
    metrics.finish()

    failed = [
        {
            "task_id": run.task.id,
            "error": run.error,
            "exit_code": run.exit_code,
            "timed_out": run.timed_out,
        }
        for run in rollout.runs
        if not run.success
    ]
    payload: dict[str, object] = {
        "run_dir": str(store.run_dir),
        "project": developer.name,
        "summary": rollout.summary,
        "failed": failed,
        "next": f"trailrig inspect {store.run_dir}",
    }
    store.write_json("developer/summary.json", payload)
    return payload


def run_application(
    config_path: str | Path = DEFAULT_CONFIG_NAME,
    *,
    train: bool,
    task_id: str | None = None,
    max_tasks: int | None = None,
    steps: int = 1,
    save_every: int | None = None,
    seed: int | None = None,
    runtime_mode: str | None = None,
    workers: int | None = None,
    capacity: int | None = None,
) -> dict[str, Any]:
    """Run a developer project on the real local or Go-backed TrailRig path."""
    developer = DeveloperConfig.load(Path(config_path))
    mode = runtime_mode or str(developer.runtime.get("mode", "sandbox"))
    if mode not in ("local", "sandbox"):
        raise ConfigurationError("runtime mode must be local or sandbox")
    if mode == "local":
        if train:
            raise ConfigurationError(
                "training requires runtime.mode=sandbox; use `trailrig dev` "
                "for local interface checks"
            )
        return run_development(
            developer.source_path,
            task_id=task_id,
            max_tasks=max_tasks,
        )
    if sys.platform != "linux":
        raise ConfigurationError(
            "runtime.mode=sandbox requires Linux; use `trailrig dev` locally "
            "or run this command from Linux/WSL"
        )

    from trailrig.control.go_distributed import run_go_distributed

    external = developer.to_external()
    runtime = developer.runtime
    go_dir = _resolve_go_dir(developer.project_root, runtime)
    bin_dir = _resolve_runtime_directory(
        developer.project_root,
        runtime.get("bin_dir"),
        "TRAILRIG_BIN_DIR",
    )
    has_binaries = bin_dir is not None and all(
        (bin_dir / name).is_file() for name in ("trailrigd", "trailrig-worker")
    )
    has_path_binaries = all(
        shutil.which(name) is not None for name in ("trailrigd", "trailrig-worker")
    )
    if go_dir is None and not has_binaries and not has_path_binaries:
        raise ConfigurationError(
            "Go sandbox source or binaries were not found; set runtime.go_dir "
            "to the TrailRig go/ directory, runtime.bin_dir, or TRAILRIG_GO_DIR"
        )
    with tempfile.TemporaryDirectory(prefix="trailrig-developer-") as directory:
        effective = Path(directory) / "trailrig.json"
        effective.write_text(
            json.dumps(external.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return run_go_distributed(
            config_path=effective,
            workers=workers or int(runtime.get("workers", 1)),
            max_tasks=max_tasks,
            train=train,
            task_id=task_id,
            steps=steps,
            save_every=save_every,
            seed=seed,
            capacity=capacity or int(runtime.get("capacity", 1)),
            go_dir=go_dir,
            bin_dir=bin_dir,
            control_binary=(
                str(_runtime_path(developer.project_root, runtime["control_binary"]))
                if runtime.get("control_binary")
                else None
            ),
            worker_binary=(
                str(_runtime_path(developer.project_root, runtime["worker_binary"]))
                if runtime.get("worker_binary")
                else None
            ),
            state_dir=_runtime_path(developer.project_root, runtime.get("state_dir")),
            cgroup_root=(str(runtime["cgroup_root"]) if runtime.get("cgroup_root") else None),
            userns=bool(runtime.get("userns", False)),
            timeout_seconds=float(runtime.get("timeout_seconds", 900)),
        )


def _runtime_path(project_root: Path, value: object) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError("runtime paths must be non-empty strings")
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _resolve_runtime_directory(
    project_root: Path,
    configured: object,
    environment_name: str,
) -> Path | None:
    value = configured if configured is not None else os.environ.get(environment_name)
    return _runtime_path(project_root, value)


def _resolve_go_dir(project_root: Path, runtime: dict[str, Any]) -> Path | None:
    configured = runtime.get("go_dir")
    if configured is not None:
        path = _runtime_path(project_root, configured)
        if path is None or not (path / "go.mod").is_file():
            raise ConfigurationError(f"runtime.go_dir does not contain go.mod: {path}")
        return path
    environment = os.environ.get("TRAILRIG_GO_DIR")
    if environment:
        path = _runtime_path(project_root, environment)
        if path is None or not (path / "go.mod").is_file():
            raise ConfigurationError(f"TRAILRIG_GO_DIR does not contain go.mod: {path}")
        return path
    candidates = (
        project_root / "go",
        Path(__file__).resolve().parents[3] / "go",
    )
    return next((path for path in candidates if (path / "go.mod").is_file()), None)


def inspect_run_data(run_dir: str | Path) -> dict[str, object]:
    root = Path(run_dir).expanduser().resolve()
    candidates = (
        root / "developer" / "summary.json",
        root / "summary.json",
        root / "go-distributed" / "summary.json",
        root / "distributed" / "summary.json",
    )
    summary_path = next((path for path in candidates if path.is_file()), None)
    if summary_path is None:
        raise ConfigurationError(f"no summary artifact found under {root}")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"cannot read run summary {summary_path}: {exc}") from exc
    if not isinstance(summary, dict):
        raise ConfigurationError(f"run summary is not an object: {summary_path}")

    index_path = root / "harness_runs" / "index.json"
    if not index_path.is_file():
        index_path = root / "go-distributed" / "harness_runs" / "index.json"
    runs: list[dict[str, object]] = []
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            index = {}
        raw_runs = index.get("runs", []) if isinstance(index, dict) else []
        if isinstance(raw_runs, list):
            runs = [dict(run) for run in raw_runs if isinstance(run, dict)]
    failures = [
        {
            "id": run.get("id"),
            "task_id": run.get("task_id"),
            "error": run.get("error"),
            "reward": run.get("total_reward"),
        }
        for run in runs
        if not run.get("success")
    ]
    return {
        "run_dir": str(root),
        "summary_path": str(summary_path),
        "summary": summary,
        "runs": len(runs),
        "failures": failures[:10],
    }


def format_inspection(payload: dict[str, object]) -> str:
    summary = payload["summary"]
    if not isinstance(summary, dict):
        summary = {}
    rollout_raw = summary.get("summary", summary)
    rollout = rollout_raw if isinstance(rollout_raw, dict) else {}
    lines = [
        f"Run: {payload['run_dir']}",
        f"Runs: {payload['runs']}",
    ]
    for key in ("tasks", "success_rate", "mean_reward", "model_calls", "response_tokens"):
        if key in rollout:
            lines.append(f"{key.replace('_', ' ').title()}: {rollout[key]}")
    failures = payload.get("failures", [])
    if isinstance(failures, list) and failures:
        lines.append("Failures:")
        for failure in failures:
            if isinstance(failure, dict):
                lines.append(
                    f"- {failure.get('task_id')}: {failure.get('error') or 'model/task failure'}"
                )
    return "\n".join(lines)
