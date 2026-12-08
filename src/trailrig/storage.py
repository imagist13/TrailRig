"""Run directories, JSON artifacts, and JSONL trajectory storage."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from trailrig.contracts import Episode, to_jsonable
from trailrig.external.contracts import RUN_INDEX_FORMAT
from trailrig.rollouts.engine import RolloutBatch


def _json_dump(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(to_jsonable(value), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


class RunStore:
    """Persist reproducible rollout and training artifacts."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def create(cls, output_dir: Path, run_name: str | None = None) -> RunStore:
        name = run_name or f"trailrig-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        run_dir = output_dir / name
        if run_dir.exists():
            raise FileExistsError(f"run directory already exists: {run_dir}")
        return cls(run_dir)

    def write_json(self, relative_path: str, value: Any) -> Path:
        path = self.run_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        _json_dump(path, value)
        return path

    def append_jsonl(self, relative_path: str, values: Iterable[Mapping[str, Any]]) -> Path:
        path = self.run_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for value in values:
                handle.write(json.dumps(to_jsonable(value), ensure_ascii=False) + "\n")
        return path

    def write_rollout(self, batch: RolloutBatch) -> None:
        self.append_jsonl("episodes.jsonl", (episode.to_dict() for episode in batch.episodes))
        self.write_json("summary.json", batch.summary)

    def write_external_rollout(self, batch: object, prefix: str | None = None) -> None:
        runs = batch.runs
        summary = batch.summary
        base = f"{prefix.rstrip('/')}/" if prefix else ""
        self.append_jsonl(f"{base}harness_runs.jsonl", (run.to_compact_dict() for run in runs))
        self.write_json(
            f"{base}harness_runs/index.json",
            {
                "format": RUN_INDEX_FORMAT,
                "canonical": f"{base}harness_runs.jsonl",
                "runs": [run.to_index_dict() for run in runs],
            },
        )
        self.write_json(f"{base}summary.json", summary)

    def write_config(self, config: Mapping[str, Any]) -> Path:
        return self.write_json("config.json", config)

    def write_episode(self, episode: Episode) -> Path:
        path = self.run_dir / "episodes" / f"{episode.id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        _json_dump(path, episode)
        return path
