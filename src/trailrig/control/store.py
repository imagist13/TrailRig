"""SQLite-backed episode queue and worker registry."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from trailrig.control.models import EpisodeJob, EpisodeRecord


def _now() -> datetime:
    return datetime.now(UTC)


class EpisodeStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _initialize(self) -> None:
        with self._lock, self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS workers (
                    worker_id TEXT PRIMARY KEY,
                    capacity INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    last_heartbeat TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    job_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    worker_id TEXT,
                    lease_until TEXT,
                    result_json TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_episodes_status
                    ON episodes(status, created_at);
                CREATE INDEX IF NOT EXISTS idx_episodes_experiment
                    ON episodes(experiment_id);
                """
            )

    def register_worker(self, worker_id: str, capacity: int) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO workers(worker_id, capacity, status, last_heartbeat)
                VALUES (?, ?, 'active', ?)
                ON CONFLICT(worker_id) DO UPDATE SET
                    capacity=excluded.capacity,
                    status='active',
                    last_heartbeat=excluded.last_heartbeat
                """,
                (worker_id, capacity, _now().isoformat()),
            )

    def heartbeat(self, worker_id: str, capacity: int) -> None:
        self.register_worker(worker_id, capacity)

    def drain_worker(self, worker_id: str) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                "UPDATE workers SET status='draining' WHERE worker_id=?",
                (worker_id,),
            )

    def list_workers(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute("SELECT * FROM workers ORDER BY worker_id").fetchall()
        return [dict(row) for row in rows]

    def submit(self, jobs: list[EpisodeJob]) -> int:
        now = _now().isoformat()
        with self._lock, self._connect() as connection:
            connection.executemany(
                """
                INSERT INTO episodes(
                    episode_id, experiment_id, job_json, status, created_at, updated_at
                ) VALUES (?, ?, ?, 'pending', ?, ?)
                """,
                [
                    (
                        job.episode_id,
                        job.experiment_id,
                        job.model_dump_json(),
                        now,
                        now,
                    )
                    for job in jobs
                ],
            )
        return len(jobs)

    def claim(
        self,
        worker_id: str,
        capacity: int,
        lease_seconds: int,
    ) -> EpisodeJob | None:
        now = _now()
        now_text = now.isoformat()
        lease_until = (now + timedelta(seconds=lease_seconds)).isoformat()
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            worker = connection.execute(
                "SELECT capacity, status FROM workers WHERE worker_id=?",
                (worker_id,),
            ).fetchone()
            if worker is None or worker["status"] != "active":
                connection.rollback()
                return None
            active = connection.execute(
                "SELECT COUNT(*) FROM episodes WHERE status='running' AND worker_id=?",
                (worker_id,),
            ).fetchone()[0]
            effective_capacity = min(capacity, int(worker["capacity"]))
            if active >= effective_capacity:
                connection.rollback()
                return None
            connection.execute(
                """
                UPDATE episodes SET status='pending', worker_id=NULL,
                    lease_until=NULL, updated_at=?
                WHERE status='running' AND lease_until < ?
                """,
                (now_text, now_text),
            )
            row = connection.execute(
                "SELECT episode_id, job_json FROM episodes "
                "WHERE status='pending' ORDER BY created_at LIMIT 1"
            ).fetchone()
            if row is None:
                connection.commit()
                return None
            connection.execute(
                """
                UPDATE episodes SET status='running', worker_id=?,
                    lease_until=?, updated_at=?
                WHERE episode_id=?
                """,
                (worker_id, lease_until, now_text, row["episode_id"]),
            )
            connection.commit()
        return EpisodeJob.model_validate_json(row["job_json"])

    def complete(
        self,
        episode_id: str,
        worker_id: str,
        status: str,
        result: dict[str, Any] | None,
        error: str | None,
    ) -> None:
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE episodes SET status=?, result_json=?, error=?,
                    lease_until=NULL, updated_at=?
                WHERE episode_id=? AND worker_id=? AND status='running'
                """,
                (
                    status,
                    json.dumps(result, ensure_ascii=False) if result is not None else None,
                    error,
                    _now().isoformat(),
                    episode_id,
                    worker_id,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError("episode is not leased by this worker")

    def episode(self, episode_id: str) -> EpisodeRecord:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM episodes WHERE episode_id=?",
                (episode_id,),
            ).fetchone()
        if row is None:
            raise KeyError(episode_id)
        return self._record(row)

    def experiment(self, experiment_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM episodes WHERE experiment_id=? ORDER BY created_at",
                (experiment_id,),
            ).fetchall()
        records = [self._record(row) for row in rows]
        statuses: dict[str, int] = {}
        for record in records:
            statuses[record.status] = statuses.get(record.status, 0) + 1
        worker_counts: dict[str, int] = {}
        for record in records:
            if record.worker_id is not None:
                worker_counts[record.worker_id] = worker_counts.get(record.worker_id, 0) + 1
        completed = [record.result for record in records if record.result is not None]
        return {
            "experiment_id": experiment_id,
            "episodes": len(records),
            "statuses": statuses,
            "workers": sorted(
                {record.worker_id for record in records if record.worker_id is not None}
            ),
            "worker_counts": worker_counts,
            "results": completed,
            "terminal": bool(records)
            and all(record.status in {"completed", "failed"} for record in records),
        }

    @staticmethod
    def _record(row: sqlite3.Row) -> EpisodeRecord:
        return EpisodeRecord(
            episode_id=row["episode_id"],
            experiment_id=row["experiment_id"],
            status=row["status"],
            worker_id=row["worker_id"],
            result=(json.loads(row["result_json"]) if row["result_json"] is not None else None),
            error=row["error"],
        )


def new_episode_id() -> str:
    return uuid.uuid4().hex
