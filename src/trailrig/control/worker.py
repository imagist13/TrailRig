"""Pull-based execution worker for TrailRig episodes."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx

from trailrig.contracts import Task
from trailrig.errors import ConfigurationError
from trailrig.external.config import ExternalConfig
from trailrig.external.contracts import HarnessRun
from trailrig.external.rewards import (
    ExternalCounterReward,
    HostHumanEvalReward,
    HumanEvalReward,
    PiArtifactReward,
)
from trailrig.external.runner import LocalHarnessRunner
from trailrig.gateway.backends import PyTriOSamplingBackend
from trailrig.gateway.server import ModelGateway


def _reward(config: ExternalConfig) -> Any:
    kind = config.reward.get("kind")
    if kind == "counter":
        return ExternalCounterReward()
    if kind == "files":
        return PiArtifactReward()
    if kind == "humaneval":
        return HumanEvalReward(
            str(
                config.reward.get(
                    "image",
                    config.harness.container_image or "trailrig-pi:local",
                )
            ),
            timeout_seconds=int(config.reward.get("timeout_seconds", 15)),
        )
    if kind == "host_humaneval":
        return HostHumanEvalReward(timeout_seconds=int(config.reward.get("timeout_seconds", 15)))
    raise ConfigurationError(f"unsupported reward kind {kind!r}")


def _create_backend(config: ExternalConfig) -> PyTriOSamplingBackend:
    if config.backend.get("kind") != "pytrio":
        raise ConfigurationError("distributed workers currently require backend.kind=pytrio")
    try:
        import pytrio

        service = pytrio.ServiceClient()
        model_path = config.backend.get("model_path")
        sampling_client = service.create_sampling_client(
            base_model=config.model,
            model_path=str(model_path) if model_path else None,
        )
    except Exception as exc:
        raise ConfigurationError(
            f"cannot initialise worker backend: {type(exc).__name__}: {exc}"
        ) from exc
    return PyTriOSamplingBackend(
        sampling_client,
        sampling_client.get_tokenizer(),
        str(model_path or config.model),
        enable_thinking=bool(config.backend.get("enable_thinking", False)),
        sdk=pytrio,
    )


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
    config = ExternalConfig.load(config_path.resolve())
    if model_path:
        config = replace(config, backend={**config.backend, "model_path": model_path})
    backend = _create_backend(config)
    reward = _reward(config)
    sessions_root = (output_dir or config.output_dir) / worker_id
    sessions_root.mkdir(parents=True, exist_ok=True)
    jobs_completed = 0
    base_url = coordinator.rstrip("/")

    with httpx.Client(timeout=30.0) as client, ModelGateway(backend) as gateway:
        client.post(
            f"{base_url}/v1/workers/register",
            json={"worker_id": worker_id, "capacity": capacity},
        ).raise_for_status()
        while max_jobs is None or jobs_completed < max_jobs:
            try:
                client.post(
                    f"{base_url}/v1/workers/heartbeat",
                    json={"worker_id": worker_id, "capacity": capacity},
                ).raise_for_status()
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
                    time.sleep(poll_seconds)
                    continue
                episode_id = job["episode_id"]
                try:
                    task = Task(
                        id=job["task_id"],
                        instruction=job["instruction"],
                        payload=job["payload"],
                        metadata=job["task_metadata"],
                    )
                    runner = LocalHarnessRunner(
                        gateway=gateway,
                        spec=config.harness,
                        output_dir=sessions_root,
                        model=config.model,
                    )
                    run: HarnessRun = runner.run(
                        task,
                        group_id=job["group_id"],
                        sample_index=int(job["sample_index"]),
                    )
                    run.metadata = {**run.metadata, "worker_id": worker_id}
                    run.record_reward(reward.score(task, run))
                    result = run.to_dict()
                    status = "completed"
                    error = None
                except Exception as exc:
                    result = {}
                    status = "failed"
                    error = f"{type(exc).__name__}: {exc}"
                client.post(
                    f"{base_url}/v1/episodes/{episode_id}/complete",
                    params={"worker_id": worker_id},
                    json={"status": status, "result": result, "error": error},
                ).raise_for_status()
                jobs_completed += 1
            except httpx.HTTPError:
                time.sleep(max(poll_seconds, 2.0))
