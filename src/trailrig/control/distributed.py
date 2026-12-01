"""End-to-end local multi-worker experiment."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from trailrig.control.api import create_app
from trailrig.control.store import new_episode_id
from trailrig.errors import ConfigurationError
from trailrig.external.config import ExternalConfig
from trailrig.external.contracts import (
    ExternalRolloutBatch,
    HarnessRun,
    summarize_harness_runs,
)
from trailrig.external.trainer import HarnessGRPOTrainer
from trailrig.integrations.pytrio_backend import PyTRIOOptimizer
from trailrig.provenance import collect_provenance
from trailrig.storage import RunStore
from trailrig.tasks import JsonTaskSource
from trailrig.tracking import build_metrics_sink
from trailrig.tracking.factory import prefixed
from trailrig.trainers.grpo import TrainingBatch


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _selected_tasks(
    config: ExternalConfig,
    *,
    max_tasks: int,
    task_id: str | None = None,
) -> list[Any]:
    tasks = list(JsonTaskSource.from_file(config.task_file).tasks)
    if config.task_split:
        tasks = [task for task in tasks if task.metadata.get("split") == config.task_split]
    if not tasks:
        raise ConfigurationError(f"no tasks matched split {config.task_split!r}")
    if task_id:
        tasks = [task for task in tasks if task.id == task_id]
    if not tasks:
        raise ConfigurationError(f"no tasks matched task_id {task_id!r}")
    return tasks[:max_tasks]


def _wait_http(url: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            response = httpx.get(url, timeout=1.0)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise TimeoutError(f"service did not become ready: {url}")


def _stop_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def run_distributed_smoke(
    *,
    config_path: Path,
    workers: int,
    max_tasks: int,
    split: str | None,
    timeout_seconds: float = 900.0,
    train: bool = True,
    model_path: str | None = None,
    task_id: str | None = None,
    group_size: int | None = None,
) -> dict[str, Any]:
    config = ExternalConfig.load(config_path.resolve())
    if split:
        config = replace(config, task_split=split)
    if model_path:
        config = replace(config, backend={**config.backend, "model_path": model_path})
    if group_size is not None:
        config = replace(config, group_size=group_size)
    if config.backend.get("kind") != "pytrio":
        raise ConfigurationError("distributed smoke requires backend.kind=pytrio")
    tasks = _selected_tasks(config, max_tasks=max_tasks, task_id=task_id)
    if not tasks:
        raise ConfigurationError("distributed smoke has no selected tasks")

    store = RunStore.create(config.output_dir, config.run_name)
    store.write_config(config.to_dict())
    store.write_json(
        "provenance.json",
        collect_provenance(
            project_root=Path.cwd().resolve(),
            task_file=config.task_file,
            extra={
                "model": config.model,
                "harness": config.harness.name,
                "workers": workers,
                "task_split": config.task_split,
            },
        ),
    )
    metrics = build_metrics_sink(
        store,
        tracking=config.tracking,
        run_config={
            "model": config.model,
            "harness": config.harness.name,
            "task_split": config.task_split,
            "group_size": config.group_size,
            "workers": workers,
            "training": config.training,
        },
    )
    port = _free_port()
    coordinator = f"http://127.0.0.1:{port}"
    app = create_app(store.run_dir / "control.sqlite3")
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()
    _wait_http(f"{coordinator}/health")

    worker_dir = store.run_dir / "workers"
    worker_dir.mkdir(parents=True, exist_ok=True)
    worker_processes: list[subprocess.Popen[str]] = []
    log_handles = []
    source_root = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        f"{source_root}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else source_root
    )
    try:
        for index in range(workers):
            worker_id = f"worker-{index + 1}"
            log_handle = (worker_dir / f"{worker_id}.log").open("w", encoding="utf-8")
            log_handles.append(log_handle)
            worker_processes.append(
                subprocess.Popen(
                    (
                        sys.executable,
                        "-m",
                        "trailrig",
                        "worker",
                        "--coordinator",
                        coordinator,
                        "--config",
                        str(config_path.resolve()),
                        "--worker-id",
                        worker_id,
                        "--output-dir",
                        str(worker_dir),
                        "--poll-seconds",
                        "0.2",
                        *(("--model-path", model_path) if model_path is not None else ()),
                    ),
                    env=env,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            )

        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            response = httpx.get(f"{coordinator}/v1/workers", timeout=5)
            response.raise_for_status()
            if len(response.json()["workers"]) >= workers:
                break
            time.sleep(0.2)
        else:
            raise TimeoutError("workers did not register")

        experiment_id = f"exp-{uuid.uuid4().hex[:12]}"
        episodes = []
        for task in tasks:
            for sample_index in range(config.group_size):
                episodes.append(
                    {
                        "episode_id": new_episode_id(),
                        "experiment_id": experiment_id,
                        "task_id": task.id,
                        "instruction": task.instruction,
                        "payload": dict(task.payload),
                        "task_metadata": dict(task.metadata),
                        "group_id": task.id,
                        "sample_index": sample_index,
                    }
                )
        response = httpx.post(
            f"{coordinator}/v1/experiments/{experiment_id}/submit",
            json={"episodes": episodes},
            timeout=30,
        )
        response.raise_for_status()

        deadline = time.monotonic() + timeout_seconds
        experiment: dict[str, Any] = {}
        while time.monotonic() < deadline:
            response = httpx.get(
                f"{coordinator}/v1/experiments/{experiment_id}",
                timeout=10,
            )
            response.raise_for_status()
            experiment = response.json()
            if experiment["terminal"]:
                break
            time.sleep(0.5)
        else:
            raise TimeoutError("distributed experiment did not finish")

        runs = tuple(
            HarnessRun.from_dict(result)
            for result in experiment["results"]
            if isinstance(result, dict)
        )
        rollout = ExternalRolloutBatch(runs, summarize_harness_runs(runs))
        store.write_external_rollout(rollout, prefix="distributed")
        metrics.log(
            {
                **prefixed("rollout", rollout.summary),
                "scheduler/workers_used": len(experiment["workers"]),
                "scheduler/episodes": experiment["episodes"],
            },
            step=0,
        )

        prepared = HarnessGRPOTrainer(
            normalize_std=bool(config.training.get("normalize_std", True)),
            advantage_epsilon=float(config.training.get("advantage_epsilon", 1e-6)),
        ).prepare(rollout)
        trainable = TrainingBatch(
            examples=tuple(
                example for example in prepared.examples if abs(example.advantage) > 1e-12
            ),
            group_reward_means=prepared.group_reward_means,
            metadata=prepared.metadata,
        )
        training_result: dict[str, Any] | None = None
        checkpoint_path = None
        if train and trainable.examples:
            import pytrio

            service = pytrio.ServiceClient()
            training_client = service.create_lora_training_client(
                base_model=config.model,
                rank=int(config.training.get("rank", 16)),
                seed=config.training.get("seed"),
            )
            optimizer = PyTRIOOptimizer(
                training_client,
                learning_rate=float(config.training.get("learning_rate", 1e-5)),
                max_examples=int(config.training.get("max_examples", 32)),
                max_sequence_tokens=int(config.training.get("max_sequence_tokens", 8192)),
                sdk=pytrio,
            )
            training_result = optimizer.update(trainable).to_dict()
            saved = training_client.save_weights_for_sampler(
                name=f"{store.run_dir.name}-distributed-step-1"
            ).result()
            checkpoint_path = getattr(saved, "path", None)

        payload = {
            "run_dir": str(store.run_dir),
            "experiment_id": experiment_id,
            "workers_requested": workers,
            "workers_used": experiment["workers"],
            "worker_counts": experiment["worker_counts"],
            "episodes": experiment["episodes"],
            "statuses": experiment["statuses"],
            "rollout": rollout.summary,
            "training_eligible_examples": len(prepared.examples),
            "trainable_examples": len(trainable.examples),
            "training": training_result,
            "checkpoint_path": checkpoint_path,
        }
        store.write_json("distributed/summary.json", payload)
        if training_result is not None:
            metrics.log(prefixed("train", training_result), step=1)
        metrics.log(
            {
                "eval/trainable_examples": len(trainable.examples),
                "eval/training_eligible_examples": len(prepared.examples),
            },
            step=2,
        )
        metrics.finish()
        return payload
    finally:
        for process in worker_processes:
            _stop_process(process)
        for handle in log_handles:
            handle.close()
        server.should_exit = True
        server_thread.join(timeout=10)
