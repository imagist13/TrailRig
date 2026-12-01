"""JSON configuration loading for the first TrailRig release."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trailrig.errors import ConfigurationError


@dataclass(frozen=True, slots=True)
class TrailRigConfig:
    task_file: Path
    output_dir: Path = Path("runs")
    run_name: str | None = None
    group_size: int = 2
    max_steps: int = 8
    temperature: float = 0.0
    top_p: float = 1.0
    actor: Mapping[str, Any] = field(default_factory=lambda: {"kind": "scripted_counter"})
    reward: Mapping[str, Any] = field(default_factory=lambda: {"kind": "counter"})
    training: Mapping[str, Any] = field(
        default_factory=lambda: {
            "algorithm": "grpo",
            "normalize_std": True,
            "advantage_epsilon": 1e-6,
        }
    )

    @classmethod
    def load(cls, path: Path) -> TrailRigConfig:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(f"cannot load config {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ConfigurationError("config root must be a JSON object")

        task_file_value = payload.get("task_file")
        if not isinstance(task_file_value, str) or not task_file_value:
            raise ConfigurationError("config.task_file must be a non-empty path")
        task_file = Path(task_file_value)
        if not task_file.is_absolute():
            task_file = (path.parent / task_file).resolve()

        output_dir_value = payload.get("output_dir", "runs")
        if not isinstance(output_dir_value, str):
            raise ConfigurationError("config.output_dir must be a path string")
        output_dir = Path(output_dir_value)
        if not output_dir.is_absolute():
            output_dir = (path.parent / output_dir).resolve()

        config = cls(
            task_file=task_file,
            output_dir=output_dir,
            run_name=payload.get("run_name"),
            group_size=int(payload.get("group_size", 2)),
            max_steps=int(payload.get("max_steps", 8)),
            temperature=float(payload.get("temperature", 0.0)),
            top_p=float(payload.get("top_p", 1.0)),
            actor=dict(payload.get("actor", {"kind": "scripted_counter"})),
            reward=dict(payload.get("reward", {"kind": "counter"})),
            training=dict(
                payload.get(
                    "training",
                    {
                        "algorithm": "grpo",
                        "normalize_std": True,
                        "advantage_epsilon": 1e-6,
                    },
                )
            ),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.group_size < 1:
            raise ConfigurationError("group_size must be positive")
        if self.max_steps < 1:
            raise ConfigurationError("max_steps must be positive")
        if not 0.0 <= self.temperature <= 5.0:
            raise ConfigurationError("temperature must be between 0 and 5")
        if not 0.0 < self.top_p <= 1.0:
            raise ConfigurationError("top_p must be in (0, 1]")
        if not self.task_file.exists():
            raise ConfigurationError(f"task file does not exist: {self.task_file}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_file": str(self.task_file),
            "output_dir": str(self.output_dir),
            "run_name": self.run_name,
            "group_size": self.group_size,
            "max_steps": self.max_steps,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "actor": dict(self.actor),
            "reward": dict(self.reward),
            "training": dict(self.training),
        }
