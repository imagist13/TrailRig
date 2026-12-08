"""Pull-based execution worker for TrailRig episodes."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import httpx

from trailrig.contracts import Task
from trailrig.errors import ConfigurationError
from trailrig.external.config import ExternalConfig
from trailrig.external.contracts import HarnessRun
from trailrig.external.factories import create_backend, create_reward
from trailrig.external.runner import LocalHarnessRunner
from trailrig.gateway.server import ModelGateway

_HEARTBEAT_SECONDS = 20.0


def run_worker(
    *,
    coordinator: str,
    config_path: Path,
    worker_id: str,
    capacity: int = 1,
    output_dir: Path | None = None,
    max_jobs: int | None = None,
    poll_seconds: float = 1.0,
    model_path: str | None = None,
) -> None:
    if capacity < 1:
        raise ConfigurationError("capacity must be positive")
    config = ExternalConfig.load(config_path.resolve())
    if model_path:
        config = replace(config, backend={**config.backend, "model_path": model_path})
    if config.backend.get("kind") != "pytrio":
        raise ConfigurationError("distributed workers currently require backend.kind=pytrio")
    backend, _ = create_backend(config, training=False)
    reward = create_reward(config)
    sessions_root = (output_dir or config.output_dir) / worker_id
    sessions_root.mkdir(parents=True, exist_ok=True)
    base_url = coordinator.rstrip("/")
    stop = threading.Event()
    budget_lock = threading.Lock()
    jobs_completed = 0
    active_claims = 0

    def reserve_claim() -> bool:
        nonlocal active_claims
        with budget_lock:
            if max_jobs is not None and jobs_completed + active_claims >= max_jobs:
                return False
            active_claims += 1
            return True

    def settle_claim(*, completed: bool) -> bool:
        nonlocal active_claims, jobs_completed
        with budget_lock:
            active_claims -= 1
            if completed:
                jobs_completed += 1
            reached_limit = max_jobs is not None and jobs_completed >= max_jobs
        if reached_limit:
            stop.set()
        return reached_limit

    def run_job(job: dict[str, object]) -> tuple[dict[str, object], str, str | None]:
        try:
            task = Task(
                id=str(job["task_id"]),
                instruction=str(job["instruction"]),
                payload=dict(job["payload"]),
                metadata=dict(job["task_metadata"]),
            )
            runner = LocalHarnessRunner(
                gateway=gateway,
                spec=config.harness,
                output_dir=sessions_root,
                model=config.model,
            )
            run: HarnessRun = runner.run(
                task,
                group_id=str(job["group_id"]),
                sample_index=int(job["sample_index"]),
            )
            run.metadata = {**run.metadata, "worker_id": worker_id}
            run.record_reward(reward.score(task, run))
            return run.to_dict(), "completed", None
        except Exception as exc:
            logging.exception("worker %s episode failed", worker_id)
            return {}, "failed", f"{type(exc).__name__}: {exc}"

    def slot() -> None:
        while not stop.is_set():
            if not reserve_claim():
                return
            settled = False
            try:
                response = client.post(
                    f"{base_url}/v1/episodes/claim",
                    json={
                        "worker_id": worker_id,
                        "capacity": capacity,
                        "lease_seconds": max(60, config.harness.timeout_seconds * 2),
                    },
                )
                response.raise_for_status()
                job = response.json()["job"]
                if job is None:
                    settle_claim(completed=False)
                    settled = True
                    stop.wait(poll_seconds)
                    continue
                episode_id = str(job["episode_id"])
                result, status, error = run_job(job)
                client.post(
                    f"{base_url}/v1/episodes/{episode_id}/complete",
                    params={"worker_id": worker_id},
                    json={"status": status, "result": result, "error": error},
                ).raise_for_status()
                settle_claim(completed=True)
                settled = True
            except httpx.HTTPError as exc:
                logging.warning("worker %s control request failed: %s", worker_id, exc)
                stop.wait(max(poll_seconds, 2.0))
            finally:
                if not settled:
                    settle_claim(completed=False)

    def heartbeat_loop() -> None:
        while not stop.wait(_HEARTBEAT_SECONDS):
            try:
                client.post(
                    f"{base_url}/v1/workers/heartbeat",
                    json={"worker_id": worker_id, "capacity": capacity},
                ).raise_for_status()
            except httpx.HTTPError as exc:
                logging.warning("worker %s heartbeat failed: %s", worker_id, exc)

    with httpx.Client(timeout=30.0) as client, ModelGateway(backend) as gateway:
        client.post(
            f"{base_url}/v1/workers/register",
            json={"worker_id": worker_id, "capacity": capacity},
        ).raise_for_status()
        heartbeat = threading.Thread(target=heartbeat_loop, daemon=True)
        heartbeat.start()
        try:
            with ThreadPoolExecutor(max_workers=capacity) as executor:
                for future in [executor.submit(slot) for _ in range(capacity)]:
                    future.result()
        finally:
            stop.set()
            heartbeat.join(timeout=5)
