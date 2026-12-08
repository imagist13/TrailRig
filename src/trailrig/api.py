"""Stable public API for TrailRig 0.5 developer workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from trailrig.contracts import Completion, RewardResult, Task
from trailrig.developer.config import DeveloperConfig, load_config
from trailrig.developer.service import (
    doctor_payload,
    init_project,
    inspect_run_data,
    run_application,
    run_development,
)
from trailrig.external.contracts import HarnessRun as RunResult
from trailrig.external.contracts import HarnessSpec
from trailrig.gateway.contracts import ChatCompletionRequest, GatewayCompletion

API_VERSION = "0.5"


class Reward(Protocol):
    """Score one completed external-harness run."""

    def score(self, task: Task, run: RunResult) -> RewardResult: ...


class ModelBackend(Protocol):
    """Generate one normalized gateway completion."""

    model_version: str

    def complete(
        self,
        request: ChatCompletionRequest,
        *,
        session_id: str = "default",
    ) -> GatewayCompletion: ...


def run(
    config_path: str | Path = "trailrig.yaml",
    *,
    task_id: str | None = None,
    max_tasks: int | None = None,
) -> dict[str, object]:
    """Run a developer project and return its run summary."""
    return run_development(
        config_path,
        task_id=task_id,
        max_tasks=max_tasks,
    )


def inspect(run_dir: str | Path) -> dict[str, object]:
    """Read a run's developer-facing summary and lightweight run index."""
    return inspect_run_data(run_dir)


def run_sandbox(
    config_path: str | Path = "trailrig.yaml",
    *,
    train: bool = False,
    task_id: str | None = None,
    max_tasks: int | None = None,
    steps: int = 1,
) -> dict[str, object]:
    """Run through the configured Go sandbox, optionally with training."""
    return run_application(
        config_path,
        train=train,
        task_id=task_id,
        max_tasks=max_tasks,
        steps=steps,
    )


__all__ = [
    "API_VERSION",
    "ChatCompletionRequest",
    "Completion",
    "DeveloperConfig",
    "GatewayCompletion",
    "HarnessSpec",
    "ModelBackend",
    "Reward",
    "RunResult",
    "RewardResult",
    "Task",
    "doctor_payload",
    "init_project",
    "inspect",
    "load_config",
    "run",
    "run_sandbox",
]
