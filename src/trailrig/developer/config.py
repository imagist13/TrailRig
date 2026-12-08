"""Developer-facing YAML configuration."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from trailrig.errors import ConfigurationError
from trailrig.external.config import ExternalConfig
from trailrig.external.contracts import HarnessSpec

DEVELOPER_SCHEMA_VERSION = 1
DEFAULT_CONFIG_NAME = "trailrig.yaml"


@dataclass(frozen=True, slots=True)
class DeveloperConfig:
    """The small, documented configuration surface for developer projects."""

    source_path: Path
    project_root: Path
    name: str
    task_file: Path
    output_dir: Path
    group_size: int
    backend: dict[str, Any]
    harness: HarnessSpec
    reward: dict[str, Any]
    training: dict[str, Any]
    runtime: dict[str, Any]
    tracking: dict[str, Any] | None
    max_tasks: int | None
    run_name: str | None

    @classmethod
    def load(cls, path: Path) -> DeveloperConfig:
        path = path.resolve()
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigurationError(f"cannot load developer config {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ConfigurationError("trailrig.yaml root must be a mapping")

        schema_version = payload.get("schema_version", DEVELOPER_SCHEMA_VERSION)
        if schema_version != DEVELOPER_SCHEMA_VERSION:
            raise ConfigurationError(
                f"schema_version must be {DEVELOPER_SCHEMA_VERSION}, got {schema_version!r}"
            )
        project_root = path.parent
        name = _text(payload, "name", default=project_root.name)
        task_file = _resolve(project_root, _text(payload, "task_file"))
        output_dir = _resolve(project_root, _text(payload, "output_dir", default="runs"))

        backend = _mapping(payload, "backend")
        backend_kind = backend.get("kind")
        if backend_kind == "mock":
            backend = {**backend, "kind": "scripted_counter"}
        elif not isinstance(backend_kind, str) or not backend_kind:
            raise ConfigurationError("backend.kind must be a non-empty string")

        harness_payload = _mapping(payload, "harness")
        raw_command = harness_payload.get("command")
        if (
            not isinstance(raw_command, list)
            or not raw_command
            or any(not isinstance(part, str) or not part for part in raw_command)
        ):
            raise ConfigurationError("harness.command must be a non-empty string list")
        command = tuple(
            part.replace("{project_root}", str(project_root)).replace("{python}", sys.executable)
            for part in raw_command
        )
        env_raw = harness_payload.get("env", {})
        if not isinstance(env_raw, dict):
            raise ConfigurationError("harness.env must be a table")
        harness = HarnessSpec(
            name=_text(harness_payload, "name", default=name),
            command=command,
            result_file=_text(
                harness_payload,
                "result_file",
                default="trailrig_result.json",
            ),
            timeout_seconds=float(harness_payload.get("timeout_seconds", 60)),
            env={str(key): str(value) for key, value in env_raw.items()},
            container_image=(
                str(harness_payload["container_image"])
                if harness_payload.get("container_image")
                else None
            ),
            recipe=str(harness_payload["recipe"]) if harness_payload.get("recipe") else None,
            network=str(harness_payload.get("network", "host")),
        )
        reward = _mapping(payload, "reward", default={"kind": "counter"})
        if reward.get("kind") == "python":
            plugin_class = reward.get("class")
            if not isinstance(plugin_class, str) or not plugin_class.strip():
                raise ConfigurationError("reward.class is required when reward.kind=python")
        training = _mapping(
            payload,
            "training",
            default={"algorithm": "grpo", "optimizer": "dry_run"},
        )
        runtime = _mapping(
            payload,
            "runtime",
            default={
                "mode": "sandbox",
                "workers": 1,
                "capacity": 1,
                "timeout_seconds": 900,
            },
        )
        tracking_raw = payload.get("tracking")
        if tracking_raw is not None and not isinstance(tracking_raw, dict):
            raise ConfigurationError("tracking must be a table when present")
        max_tasks_raw = payload.get("max_tasks")
        if max_tasks_raw is not None and (
            isinstance(max_tasks_raw, bool)
            or not isinstance(max_tasks_raw, int)
            or max_tasks_raw < 1
        ):
            raise ConfigurationError("max_tasks must be a positive integer")
        run_name = payload.get("run_name")
        if run_name is not None and (not isinstance(run_name, str) or not run_name):
            raise ConfigurationError("run_name must be a non-empty string")

        config = cls(
            source_path=path,
            project_root=project_root,
            name=name,
            task_file=task_file,
            output_dir=output_dir,
            group_size=int(payload.get("group_size", 1)),
            backend=dict(backend),
            harness=harness,
            reward=dict(reward),
            training=dict(training),
            runtime=dict(runtime),
            tracking=dict(tracking_raw) if tracking_raw is not None else None,
            max_tasks=max_tasks_raw,
            run_name=run_name,
        )
        config.validate()
        return config

    def validate(self) -> None:
        if not self.name.strip():
            raise ConfigurationError("name must be non-empty")
        if self.group_size < 1:
            raise ConfigurationError("group_size must be positive")
        if not self.task_file.is_file():
            raise ConfigurationError(f"task_file does not exist: {self.task_file}")
        if self.harness.timeout_seconds <= 0:
            raise ConfigurationError("harness.timeout_seconds must be positive")
        if self.harness.network not in ("host", "none", "bridge"):
            raise ConfigurationError("harness.network must be host, none, or bridge")
        if self.backend.get("kind") not in ("scripted_counter", "pytrio", "python"):
            raise ConfigurationError(
                "backend.kind must be mock, scripted_counter, pytrio, or python"
            )
        if self.backend.get("kind") == "python":
            plugin_class = self.backend.get("class")
            if not isinstance(plugin_class, str) or not plugin_class.strip():
                raise ConfigurationError("backend.class is required when backend.kind=python")
        if self.runtime.get("mode") not in ("local", "sandbox"):
            raise ConfigurationError("runtime.mode must be local or sandbox")
        for key in ("workers", "capacity"):
            value = self.runtime.get(key, 1)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ConfigurationError(f"runtime.{key} must be a positive integer")
        timeout = self.runtime.get("timeout_seconds", 900)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ConfigurationError("runtime.timeout_seconds must be positive")

    def to_external(self) -> ExternalConfig:
        return ExternalConfig(
            task_file=self.task_file,
            output_dir=self.output_dir,
            group_size=self.group_size,
            model=str(self.backend.get("model", self.harness.name)),
            backend=(
                {**self.backend, "project_root": str(self.project_root)}
                if self.backend.get("kind") == "python"
                else dict(self.backend)
            ),
            harness=self.harness,
            training=dict(self.training),
            reward=(
                {**self.reward, "project_root": str(self.project_root)}
                if self.reward.get("kind") == "python"
                else dict(self.reward)
            ),
            tracking=dict(self.tracking) if self.tracking is not None else None,
            task_split=None,
            max_tasks=self.max_tasks,
            run_name=self.run_name,
        )


def load_config(path: str | Path = DEFAULT_CONFIG_NAME) -> DeveloperConfig:
    return DeveloperConfig.load(Path(path))


def _text(
    payload: dict[str, Any],
    key: str,
    *,
    default: str | None = None,
) -> str:
    value = payload.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{key} must be a non-empty string")
    return value


def _mapping(
    payload: dict[str, Any],
    key: str,
    *,
    default: dict[str, Any] | None = None,
) -> dict[str, Any]:
    value = payload.get(key, default)
    if not isinstance(value, dict):
        raise ConfigurationError(f"{key} must be a table")
    return dict(value)


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()
