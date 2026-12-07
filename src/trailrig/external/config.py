"""Configuration for external harness execution."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trailrig.errors import ConfigurationError
from trailrig.external.contracts import HarnessSpec


@dataclass(frozen=True, slots=True)
class ExternalConfig:
    task_file: Path
    output_dir: Path
    group_size: int
    model: str
    backend: dict[str, Any]
    harness: HarnessSpec
    training: dict[str, Any]
    reward: dict[str, Any]
    tracking: dict[str, Any] | None = None
    task_split: str | None = None
    max_tasks: int | None = None
    run_name: str | None = None

    @classmethod
    def load(cls, path: Path) -> ExternalConfig:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(f"cannot load external config {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ConfigurationError("external config root must be an object")

        project_root = path.parent.parent.resolve()
        task_file = _resolve_path(path, payload.get("task_file"), project_root)
        output_dir = _resolve_path(path, payload.get("output_dir", "runs"), project_root)
        harness_payload = payload.get("harness")
        if not isinstance(harness_payload, dict):
            raise ConfigurationError("external config requires a harness object")
        command_value = harness_payload.get("command")
        if not isinstance(command_value, list) or not command_value:
            raise ConfigurationError("harness.command must be a non-empty list")
        command = tuple(
            str(part).replace("{project_root}", str(project_root)) for part in command_value
        )
        backend = payload.get("backend", {"kind": "scripted_counter"})
        if not isinstance(backend, dict):
            raise ConfigurationError("backend must be an object")
        training = payload.get("training", {"algorithm": "grpo", "optimizer": "dry_run"})
        if not isinstance(training, dict):
            raise ConfigurationError("training must be an object")
        reward = payload.get("reward", {"kind": "counter"})
        if not isinstance(reward, dict):
            raise ConfigurationError("reward must be an object")
        tracking = payload.get("tracking")
        if tracking is not None and not isinstance(tracking, dict):
            raise ConfigurationError("tracking must be an object or null")
        model = str(backend.get("model", "Qwen/Qwen3.5-4B"))
        config = cls(
            task_file=task_file,
            output_dir=output_dir,
            group_size=int(payload.get("group_size", 2)),
            model=model,
            backend=dict(backend),
            harness=HarnessSpec(
                name=str(harness_payload.get("name", "external-harness")),
                command=command,
                result_file=str(harness_payload.get("result_file", "trailrig_result.json")),
                timeout_seconds=float(harness_payload.get("timeout_seconds", 300)),
                env={
                    str(key): str(value)
                    for key, value in dict(harness_payload.get("env", {})).items()
                },
                container_image=(
                    str(harness_payload["container_image"])
                    if harness_payload.get("container_image")
                    else None
                ),
                recipe=(str(harness_payload["recipe"]) if harness_payload.get("recipe") else None),
                network=str(harness_payload.get("network", "host")),
            ),
            training=dict(training),
            reward=dict(reward),
            tracking=dict(tracking) if tracking is not None else None,
            task_split=(
                str(payload["task_split"]) if payload.get("task_split") is not None else None
            ),
            max_tasks=(int(payload["max_tasks"]) if payload.get("max_tasks") is not None else None),
            run_name=payload.get("run_name"),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.group_size < 1:
            raise ConfigurationError("group_size must be positive")
        if not self.task_file.exists():
            raise ConfigurationError(f"task file does not exist: {self.task_file}")
        if self.harness.timeout_seconds <= 0:
            raise ConfigurationError("harness.timeout_seconds must be positive")
        if self.harness.network not in ("host", "none", "bridge"):
            raise ConfigurationError("harness.network must be host, none, or bridge")
        if self.task_split not in (None, "train", "dev", "test"):
            raise ConfigurationError("task_split must be train, dev, test, or null")
        if self.max_tasks is not None and self.max_tasks < 1:
            raise ConfigurationError("max_tasks must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_file": str(self.task_file),
            "output_dir": str(self.output_dir),
            "group_size": self.group_size,
            "model": self.model,
            "backend": dict(self.backend),
            "harness": {
                "name": self.harness.name,
                "command": list(self.harness.command),
                "result_file": self.harness.result_file,
                "timeout_seconds": self.harness.timeout_seconds,
                "env": dict(self.harness.env),
                "container_image": self.harness.container_image,
                "recipe": self.harness.recipe,
                "network": self.harness.network,
            },
            "training": dict(self.training),
            "reward": dict(self.reward),
            "tracking": dict(self.tracking) if self.tracking is not None else None,
            "task_split": self.task_split,
            "max_tasks": self.max_tasks,
            "run_name": self.run_name,
        }


def _resolve_path(
    config_path: Path,
    value: object,
    project_root: Path,
) -> Path:
    if not isinstance(value, str) or not value:
        raise ConfigurationError("path configuration value must be a non-empty string")
    value = value.replace("{project_root}", str(project_root))
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (config_path.parent / path).resolve()
