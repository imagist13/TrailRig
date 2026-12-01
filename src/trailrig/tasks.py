"""Task source implementations."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from trailrig.contracts import Task
from trailrig.errors import ConfigurationError


class JsonTaskSource:
    """Load tasks from a JSON list or a {"tasks": [...]} object."""

    def __init__(self, tasks: Sequence[Task]) -> None:
        ids = [task.id for task in tasks]
        if len(ids) != len(set(ids)):
            raise ConfigurationError("task IDs must be unique")
        self.tasks = tuple(tasks)

    @classmethod
    def from_file(cls, path: Path) -> JsonTaskSource:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(f"cannot load task file {path}: {exc}") from exc
        raw_tasks = payload.get("tasks") if isinstance(payload, dict) else payload
        if not isinstance(raw_tasks, list):
            raise ConfigurationError("task file must contain a JSON list or a tasks list")

        tasks: list[Task] = []
        for index, item in enumerate(raw_tasks):
            if not isinstance(item, dict):
                raise ConfigurationError(f"task {index} must be an object")
            try:
                tasks.append(
                    Task(
                        id=str(item["id"]),
                        instruction=str(item["instruction"]),
                        payload=dict(item.get("payload", {})),
                        metadata=dict(item.get("metadata", {})),
                        seed=item.get("seed"),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ConfigurationError(f"invalid task {index}: {exc}") from exc
        return cls(tasks)
