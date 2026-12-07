"""End-to-end orchestration for the Go control plane and sandbox workers.

This command replaces the Python control plane for the M1 vertical slice:

1. submit the selected tasks to ``trailrigd`` as one static-shard experiment;
2. start one Python agent sidecar and one Go worker per shard;
3. wait for the experiment to become terminal and read every ``run.json``
   the sidecars wrote;
4. assemble a ``HarnessRun`` batch and run a GRPO update;
5. repeat 1-4 for ``--steps`` rounds, pushing saved sampler weights to every
   sidecar between rounds, and write the per-step and run summaries.

Unlike ``distributed-smoke`` the sandbox is executed by the Go runtime, not by
Docker or by ``LocalHarnessRunner``. The Go binaries are discovered under
``go/bin`` or built on demand with ``go build``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, TextIO

import httpx

from trailrig.contracts import RewardResult, Task, to_jsonable
from trailrig.errors import ConfigurationError
from trailrig.external.config import ExternalConfig
from trailrig.external.contracts import (
    ExternalRolloutBatch,
    HarnessRun,
    summarize_harness_runs,
)
from trailrig.external.trainer import HarnessGRPOTrainer
from trailrig.gateway.backends import tokenizer_vocab_size
from trailrig.integrations.pytrio_backend import PyTRIOOptimizer
from trailrig.provenance import collect_provenance
from trailrig.storage import RunStore
from trailrig.tasks import JsonTaskSource
from trailrig.tracking import build_metrics_sink
from trailrig.tracking.factory import prefixed
from trailrig.trainers.grpo import TrainingBatch

WORKER_START_TIMEOUT = 60.0
PROCESS_STOP_TIMEOUT = 10.0


def run_go_distributed(
    *,
    config_path: Path,
    workers: int,
    max_tasks: int | None = None,
    split: str | None = None,
    timeout_seconds: float = 900.0,
    train: bool = True,
    model_path: str | None = None,
    task_id: str | None = None,
    group_size: int | None = None,
    steps: int = 1,
    save_every: int | None = None,
    seed: int | None = None,
    capacity: int = 1,
    go_dir: Path | None = None,
    bin_dir: Path | None = None,
    control_binary: str | None = None,
    worker_binary: str | None = None,
    state_dir: Path | None = None,
    userns: bool = False,
    cgroup_root: str | None = None,
    output_dir: Path | None = None,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Run one Go-backed external-harness experiment."""
    if workers < 1:
        raise ConfigurationError("--workers must be positive")
    if capacity < 1:
        raise ConfigurationError("--capacity must be positive")
    if timeout_seconds <= 0:
        raise ConfigurationError("--timeout-seconds must be positive")
    if steps < 1:
        raise ConfigurationError("--steps must be positive")
    if save_every is not None and save_every < 1:
        raise ConfigurationError("--save-every must be positive")
    if seed is not None and seed < 0:
        raise ConfigurationError("--seed must not be negative")
    if not train and steps > 1:
        raise ConfigurationError("--steps greater than 1 requires training")

    config = ExternalConfig.load(config_path.resolve())
    overrides: dict[str, Any] = {}
    if split:
        if split not in ("train", "dev", "test"):
            raise ConfigurationError("--split must be train, dev, or test")
        overrides["task_split"] = split
    if group_size is not None:
        if group_size < 1:
            raise ConfigurationError("--group-size must be positive")
        overrides["group_size"] = group_size
    if model_path:
        overrides["backend"] = {**config.backend, "model_path": model_path}
    if output_dir is not None:
        overrides["output_dir"] = Path(output_dir).resolve()
    if run_name:
        overrides["run_name"] = run_name
    if max_tasks is not None:
        overrides["max_tasks"] = max_tasks
    if seed is not None:
        overrides["training"] = {**config.training, "seed": seed}
    config = replace(config, **overrides)
    if train and config.backend.get("kind") != "pytrio":
        raise ConfigurationError(
            "go-distributed training requires backend.kind=pytrio; "
            "pass --no-train for scripted_counter"
        )
    if train and model_path:
        raise ConfigurationError(
            "go-distributed does not continue from --model-path; "
            "multi-step weight updates are pushed to the sampler inside one run"
        )
    if train and save_every is None:
        save_every = int(config.training.get("save_every", steps))
        if save_every < 1:
            raise ConfigurationError("training.save_every must be positive")
    # Resolve the training vocabulary up front so an unreachable sampler fails
    # before workers start, and so out-of-vocab chains never reach training.
    vocab_size = _sampling_vocab_size(config) if train else None

    tasks = _selected_tasks(config, max_tasks=max_tasks, task_id=task_id)
    if not tasks:
        raise ConfigurationError("go-distributed has no selected tasks")

    project_root = Path(__file__).resolve().parents[3]
    go_dir = (go_dir or project_root / "go").resolve()
    bin_dir = (bin_dir or go_dir / "bin").resolve()
    control_path, worker_path = _ensure_binaries(
        go_dir,
        bin_dir,
        control_binary=control_binary,
        worker_binary=worker_binary,
    )

    store = RunStore.create(config.output_dir, config.run_name)
    distributed_dir = store.run_dir / "go-distributed"
    process_dir = distributed_dir / "processes"
    process_dir.mkdir(parents=True, exist_ok=True)
    state_dir = (state_dir or distributed_dir / "sandbox").resolve()
    results_dir = distributed_dir / "agent-results"
    results_dir.mkdir(parents=True, exist_ok=True)
    effective_config = _write_effective_config(config, distributed_dir)
    store.write_config(config.to_dict())
    store.write_json(
        "provenance.json",
        collect_provenance(
            project_root=Path.cwd().resolve(),
            task_file=config.task_file,
            extra={
                "model": config.model,
                "harness": config.harness.name,
                "task_split": config.task_split,
                "workers": workers,
                "scheduler": "go-static-shard",
                "go_control_binary": control_path,
                "go_worker_binary": worker_path,
            },
        ),
    )
    metrics = build_metrics_sink(
        store,
        tracking=config.tracking,
        run_config={
            "trailrig_version": _version(),
            "model": config.model,
            "harness": config.harness.name,
            "task_split": config.task_split,
            "group_size": config.group_size,
            "workers": workers,
            "backend": config.backend,
            "training": config.training,
            "reward": config.reward,
            "scheduler": "go-static-shard",
        },
    )

    coordinator_token = uuid.uuid4().hex
    agent_token = uuid.uuid4().hex
    gateway_token = uuid.uuid4().hex
    processes: list[tuple[str, subprocess.Popen[str]]] = []
    handles: list[TextIO] = []
    env = _process_environment()
    try:
        control_ready = process_dir / "control.addr"
        control_process, control_log = _spawn(
            "trailrigd",
            (
                control_path,
                "--store",
                str(distributed_dir / "control.sqlite3"),
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--token",
                coordinator_token,
                "--ready-file",
                str(control_ready),
            ),
            cwd=project_root,
            env=env,
            log_path=process_dir / "control.log",
        )
        processes.append(("trailrigd", control_process))
        handles.append(control_log)
        _wait_for_file(control_ready, control_process, 30.0, "trailrigd")
        coordinator = f"http://{control_ready.read_text(encoding='utf-8').strip()}"
        _wait_http(f"{coordinator}/v1/health", None, 30.0)

        sidecars: list[dict[str, Any]] = []
        for shard in range(workers):
            ready = process_dir / f"sidecar-{shard}.json"
            process, log_handle = _spawn(
                f"agent-sidecar-{shard}",
                (
                    sys.executable,
                    "-m",
                    "trailrig",
                    "agent",
                    "--config",
                    str(effective_config),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "0",
                    "--gateway-port",
                    "0",
                    "--token",
                    agent_token,
                    "--gateway-token",
                    gateway_token,
                    "--results-dir",
                    str(results_dir),
                    "--ready-file",
                    str(ready),
                ),
                cwd=project_root,
                env=env,
                log_path=process_dir / f"sidecar-{shard}.log",
            )
            processes.append((f"agent-sidecar-{shard}", process))
            handles.append(log_handle)
            _wait_for_file(ready, process, 60.0, f"agent sidecar {shard}")
            payload = json.loads(ready.read_text(encoding="utf-8"))
            _wait_http(payload["agent_url"] + "/health", None, 30.0)
            sidecars.append(payload)

        worker_outputs = distributed_dir / "workers"
        for shard, sidecar in enumerate(sidecars):
            command: list[str] = [
                worker_path,
                "--coordinator",
                coordinator,
                "--token",
                coordinator_token,
                "--agent-url",
                sidecar["agent_url"],
                "--agent-token",
                agent_token,
                "--worker-id",
                f"go-worker-{shard}",
                "--shard-index",
                str(shard),
                "--shard-count",
                str(workers),
                "--capacity",
                str(capacity),
                # Bridge IPAM, global interface locks and the image cache live
                # under state_dir. Every worker must use the same state root;
                # per-shard isolation belongs to --output-dir below.
                "--state-dir",
                str(state_dir),
                "--output-dir",
                str(worker_outputs / f"shard-{shard}"),
                "--poll-interval",
                "200ms",
                "--heartbeat-interval",
                "10s",
            ]
            if userns:
                command.append("--userns")
            if cgroup_root:
                command.extend(("--cgroup-root", cgroup_root))
            process, log_handle = _spawn(
                f"go-worker-{shard}",
                tuple(command),
                cwd=project_root,
                env=env,
                log_path=process_dir / f"worker-{shard}.log",
            )
            processes.append((f"go-worker-{shard}", process))
            handles.append(log_handle)

        registered = _wait_for_registration(
            coordinator,
            coordinator_token,
            set(range(workers)),
            WORKER_START_TIMEOUT,
            processes,
        )
        worker_shards = {
            str(worker["worker_id"]): int(worker["shard_index"])
            for worker in registered
            if worker.get("status") == "active"
        }
        trainer = HarnessGRPOTrainer(
            normalize_std=bool(config.training.get("normalize_std", True)),
            advantage_epsilon=float(config.training.get("advantage_epsilon", 1e-6)),
            vocab_size=vocab_size,
        )
        experiment_ids: list[str] = []
        checkpoints: list[dict[str, Any]] = []
        step_summaries: list[dict[str, Any]] = []
        training_sdk: Any | None = None
        training_client: Any | None = None
        sampler_path: str | None = config.backend.get("model_path")
        loaded_sampler_path: str | None = None
        summary: dict[str, Any] = {}
        rollout: ExternalRolloutBatch | None = None
        prepared = None
        trainable = None
        training_result: dict[str, Any] | None = None

        for step in range(1, steps + 1):
            # A single-step run keeps the M1 layout; longer runs keep one
            # directory per step so rollout and training artifacts do not mix.
            prefix = "go-distributed" if steps == 1 else f"go-distributed/steps/{step:04d}"
            sampler_push: list[dict[str, Any]] | None = None
            if step > 1 and sampler_path is not None and sampler_path != loaded_sampler_path:
                sampler_push = _push_sampler(sidecars, agent_token, sampler_path)
                loaded_sampler_path = sampler_path

            experiment_id = f"exp-{uuid.uuid4().hex[:12]}"
            experiment_ids.append(experiment_id)
            submission = build_experiment_submission(
                experiment_id,
                tasks,
                shard_count=workers,
                group_size=config.group_size,
            )
            _submit_experiment(coordinator, coordinator_token, submission)
            summary = _wait_for_experiment(
                coordinator,
                coordinator_token,
                experiment_id,
                timeout_seconds,
            )
            runs = collect_harness_runs(
                summary,
                tasks=tasks,
                run_dir=store.run_dir,
                config=config,
            )
            rollout = ExternalRolloutBatch(runs, summarize_harness_runs(runs))
            store.write_external_rollout(rollout, prefix=prefix)
            metrics.log(
                {
                    **prefixed("rollout", rollout.summary),
                    "scheduler/workers_used": len(summary.get("workers", [])),
                    "scheduler/episodes": summary.get("episodes", 0),
                    "scheduler/shard_count": workers,
                    "train/step": step,
                },
                step=step - 1,
            )

            prepared = trainer.prepare(rollout)
            trainable = TrainingBatch(
                examples=tuple(
                    example for example in prepared.examples if abs(example.advantage) > 1e-12
                ),
                group_reward_means=prepared.group_reward_means,
                metadata=prepared.metadata,
            )
            store.write_json(
                f"{prefix}/training/batch.json",
                {
                    "group_reward_means": prepared.group_reward_means,
                    "metadata": prepared.metadata,
                },
            )
            store.append_jsonl(
                f"{prefix}/training/examples.jsonl",
                (
                    {
                        "group_id": example.group_id,
                        "episode_id": example.episode_id,
                        "turn_index": example.turn_index,
                        "sequence_ids": example.sequence_ids,
                        "old_logprobs": example.old_logprobs,
                        "loss_mask": example.loss_mask,
                        "advantage": example.advantage,
                        "reward": example.reward,
                        "metadata": example.metadata,
                    }
                    for example in trainable.examples
                ),
            )

            update: dict[str, Any] | None = None
            if train and trainable.examples:
                if training_client is None:
                    training_sdk, training_client = _create_training_client(config)
                update = _update_weights(training_sdk, training_client, config, trainable)
                training_result = update

            checkpoint: dict[str, Any] | None = None
            if (
                train
                and training_client is not None
                and (step % int(save_every or steps) == 0 or step == steps)
            ):
                saved_path = _save_sampler(
                    training_client,
                    f"{store.run_dir.name}-go-distributed-step-{step}",
                )
                checkpoint = {"step": step, "path": saved_path}
                checkpoints.append(checkpoint)
                if saved_path:
                    sampler_path = saved_path

            step_payload: dict[str, Any] = {
                "step": step,
                "experiment_id": experiment_id,
                "rollout": rollout.summary,
                "groups": prepared.group_reward_means,
                "examples": len(prepared.examples),
                "trainable_examples": len(trainable.examples),
                "sequence_modes": prepared.metadata["sequence_modes"],
                "update": update,
                "checkpoint": checkpoint,
                "sampler": {
                    "model_path": sampler_path,
                    "model": config.model,
                    "push": sampler_push,
                },
            }
            if update is None:
                step_payload["note"] = (
                    "no training update was sent"
                    if not train
                    else "no non-zero-advantage samples; weights unchanged"
                )
            store.write_json(f"{prefix}/training/summary.json", step_payload)
            metrics.log(
                {
                    **prefixed("train", update or {}),
                    "train/trainable_examples": len(trainable.examples),
                    "train/step": step,
                },
                step=step,
            )
            step_summaries.append(step_payload)

        if rollout is None or prepared is None or trainable is None:
            raise ConfigurationError("go-distributed ran no rollout steps")
        checkpoint_path = checkpoints[-1]["path"] if checkpoints else None
        payload: dict[str, Any] = {
            "run_dir": str(store.run_dir),
            "experiment_id": experiment_ids[-1],
            "workers_requested": workers,
            "workers_used": summary.get("workers", []),
            "worker_shards": worker_shards,
            "episodes": summary.get("episodes", 0),
            "statuses": summary.get("statuses", {}),
            "shard_counts": summary.get("shard_counts", {}),
            "rollout": rollout.summary,
            "training_eligible_examples": len(prepared.examples),
            "trainable_examples": len(trainable.examples),
            "training": training_result,
            "checkpoint_path": checkpoint_path,
            "steps": steps,
            "experiment_ids": experiment_ids,
            "checkpoints": checkpoints,
            "step_summaries": step_summaries,
            "sampler_model_path": sampler_path,
            "agent_results_dir": str(results_dir),
            "process_logs": str(process_dir),
        }
        if training_result is None:
            payload["note"] = (
                "no training update was sent"
                if not train
                else "no non-zero-advantage samples; weights unchanged"
            )
        store.write_json("go-distributed/summary.json", payload)
        metrics.log(
            {
                "eval/trainable_examples": len(trainable.examples),
                "eval/training_eligible_examples": len(prepared.examples),
                "run/steps": steps,
                "run/checkpoints": len(checkpoints),
            },
            step=steps + 1,
        )
        metrics.finish()
        return payload
    except ConfigurationError:
        raise
    except Exception as exc:
        raise ConfigurationError(
            f"go-distributed failed: {type(exc).__name__}: {exc}; logs: {process_dir}"
        ) from exc
    finally:
        for _, process in reversed(processes):
            _stop_process(process)
        for handle in handles:
            handle.close()


def _selected_tasks(
    config: ExternalConfig,
    *,
    max_tasks: int | None,
    task_id: str | None,
) -> list[Task]:
    tasks = list(JsonTaskSource.from_file(config.task_file).tasks)
    if config.task_split:
        tasks = [task for task in tasks if task.metadata.get("split") == config.task_split]
    if task_id:
        tasks = [task for task in tasks if task.id == task_id]
    if not tasks:
        raise ConfigurationError(
            f"no tasks matched split={config.task_split!r} task_id={task_id!r} "
            f"in {config.task_file}"
        )
    limit = max_tasks if max_tasks is not None else config.max_tasks
    if limit is not None:
        if limit < 1:
            raise ConfigurationError("max_tasks must be positive")
        tasks = tasks[:limit]
    return tasks


def build_experiment_submission(
    experiment_id: str,
    tasks: Sequence[Task],
    *,
    shard_count: int,
    group_size: int,
) -> dict[str, Any]:
    """Build the Go control-plane submission for a static-shard experiment."""
    return {
        "experiment_id": experiment_id,
        "shard_count": shard_count,
        "group_size": group_size,
        "tasks": [
            {
                "task_id": task.id,
                "group_id": task.id,
                "task": to_jsonable(task),
            }
            for task in tasks
        ],
    }


def collect_harness_runs(
    summary: Mapping[str, Any],
    *,
    tasks: Sequence[Task],
    run_dir: Path,
    config: ExternalConfig,
) -> tuple[HarnessRun, ...]:
    """Read every sidecar run JSON, synthesizing records for missing results."""
    task_by_id = {task.id: task for task in tasks}
    runs: list[HarnessRun] = []
    results = summary.get("results")
    if not isinstance(results, list):
        raise ConfigurationError("control plane experiment summary has no result list")
    for result in results:
        if not isinstance(result, Mapping):
            continue
        task_id = str(result.get("task_id", ""))
        task = task_by_id.get(task_id)
        if task is None:
            task = Task(id=task_id or "unknown-task", instruction="")
        run = _load_run(result, run_dir)
        if run is None:
            run = _failed_run(result, task, run_dir, config)
        runs.append(run)
    return tuple(runs)


def _load_run(result: Mapping[str, Any], run_dir: Path) -> HarnessRun | None:
    result_path = result.get("result_path")
    if not isinstance(result_path, str) or not result_path:
        return None
    path = Path(result_path)
    try:
        path.resolve().relative_to(run_dir.resolve())
    except (OSError, ValueError):
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping):
        return None
    try:
        return HarnessRun.from_dict(payload)
    except (KeyError, TypeError, ValueError):
        return None


def _failed_run(
    result: Mapping[str, Any],
    task: Task,
    run_dir: Path,
    config: ExternalConfig,
) -> HarnessRun:
    episode_id = str(result.get("episode_id", "episode"))
    episode_dir = run_dir / "go-distributed" / "workers" / "missing" / episode_id
    run = HarnessRun.create(
        task=task,
        group_id=str(result.get("group_id", task.id)),
        sample_index=int(result.get("sample_index", 0)),
        harness_name=config.harness.name,
        model_version=config.model,
        workspace=str(episode_dir / "workspace"),
        stdout_path=str(episode_dir / "stdout.log"),
        stderr_path=str(episode_dir / "stderr.log"),
    )
    run.metadata = {"episode_id": episode_id, "synthetic_failure": True}
    status = str(result.get("status", "failed"))
    error = str(result.get("error") or f"episode_{status}_without_result")
    run.finish(exit_code=None, timed_out=False, exchanges=(), error=error)
    run.record_reward(
        RewardResult(
            total=-1.0,
            components={"infrastructure": -1.0},
            success=False,
            metadata={"error": error},
        )
    )
    return run


def _write_effective_config(config: ExternalConfig, distributed_dir: Path) -> Path:
    path = distributed_dir / "config.effective.json"
    path.write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _process_environment() -> dict[str, str]:
    source_root = str(Path(__file__).resolve().parents[2])
    environment = os.environ.copy()
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = f"{source_root}{os.pathsep}{existing}" if existing else source_root
    return environment


def _ensure_binaries(
    go_dir: Path,
    bin_dir: Path,
    *,
    control_binary: str | None,
    worker_binary: str | None,
) -> tuple[str, str]:
    control = _binary("trailrigd", bin_dir, control_binary)
    worker = _binary("trailrig-worker", bin_dir, worker_binary)
    if control and worker:
        return control, worker
    go = shutil.which("go")
    if go is None:
        raise ConfigurationError(
            "Go binaries are missing and the Go toolchain is not installed; "
            f"build with: go -C {go_dir} build -o bin ./cmd/trailrigd ./cmd/trailrig-worker"
        )
    if not go_dir.is_dir():
        raise ConfigurationError(f"Go module directory does not exist: {go_dir}")
    bin_dir.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        (
            go,
            "build",
            "-o",
            str(bin_dir),
            "./cmd/trailrigd",
            "./cmd/trailrig-worker",
        ),
        cwd=go_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()[-2000:]
        raise ConfigurationError(f"cannot build Go binaries: {detail}")
    control = _binary("trailrigd", bin_dir, control_binary)
    worker = _binary("trailrig-worker", bin_dir, worker_binary)
    if not control or not worker:
        raise ConfigurationError(f"Go build did not produce binaries in {bin_dir}")
    return control, worker


def _binary(name: str, bin_dir: Path, override: str | None) -> str | None:
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_file():
            raise ConfigurationError(f"binary does not exist: {path}")
        return str(path)
    suffix = ".exe" if os.name == "nt" else ""
    candidate = bin_dir / f"{name}{suffix}"
    if candidate.is_file():
        return str(candidate)
    return shutil.which(name)


def _spawn(
    name: str,
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    log_path: Path,
) -> tuple[subprocess.Popen[str], TextIO]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("w", encoding="utf-8")
    try:
        process = subprocess.Popen(
            tuple(command),
            cwd=cwd,
            env=dict(env),
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except OSError as exc:
        handle.close()
        raise ConfigurationError(f"cannot start {name}: {exc}") from exc
    return process, handle


def _stop_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=PROCESS_STOP_TIMEOUT)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=PROCESS_STOP_TIMEOUT)
        except subprocess.TimeoutExpired:
            pass


def _wait_for_file(
    path: Path,
    process: subprocess.Popen[str],
    timeout: float,
    description: str,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            return
        if process.poll() is not None:
            raise ConfigurationError(
                f"{description} exited with code {process.returncode} before becoming ready"
            )
        time.sleep(0.1)
    raise ConfigurationError(f"{description} did not become ready within {timeout:.0f}s")


def _headers(token: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def _wait_http(url: str, token: str | None, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            response = httpx.get(url, headers=_headers(token), timeout=1.0)
            if response.status_code == 200:
                return
        except httpx.HTTPError as exc:
            last_error = exc
        time.sleep(0.2)
    detail = f": {type(last_error).__name__}: {last_error}" if last_error else ""
    raise ConfigurationError(f"service did not become ready: {url}{detail}")


def _wait_for_registration(
    coordinator: str,
    token: str,
    shards: set[int],
    timeout: float,
    processes: Sequence[tuple[str, subprocess.Popen[str]]] = (),
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for name, process in processes:
            if process.poll() is not None:
                raise ConfigurationError(
                    f"{name} exited with code {process.returncode} before registering; "
                    "check the process logs"
                )
        try:
            response = httpx.get(
                f"{coordinator}/v1/workers",
                headers=_headers(token),
                timeout=5.0,
            )
            response.raise_for_status()
            workers = response.json().get("workers", [])
            active = {
                int(worker["shard_index"]) for worker in workers if worker.get("status") == "active"
            }
            if shards <= active:
                return workers
        except (AttributeError, httpx.HTTPError, KeyError, TypeError, ValueError):
            pass
        time.sleep(0.2)
    raise ConfigurationError(
        f"Go workers did not register for shards {sorted(shards)} within {timeout:.0f}s"
    )


def _submit_experiment(
    coordinator: str,
    token: str,
    submission: Mapping[str, Any],
) -> None:
    response = httpx.post(
        f"{coordinator}/v1/experiments",
        json=dict(submission),
        headers=_headers(token),
        timeout=30.0,
    )
    if response.status_code >= 400:
        raise ConfigurationError(
            f"control plane rejected the experiment: {response.status_code} {response.text.strip()}"
        )
    response.raise_for_status()


def _wait_for_experiment(
    coordinator: str,
    token: str,
    experiment_id: str,
    timeout: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            response = httpx.get(
                f"{coordinator}/v1/experiments/{experiment_id}",
                headers=_headers(token),
                timeout=10.0,
            )
            response.raise_for_status()
            summary = response.json()
            if summary.get("terminal"):
                return summary
        except httpx.HTTPError as exc:
            last_error = exc
        time.sleep(0.5)
    detail = f" ({type(last_error).__name__}: {last_error})" if last_error else ""
    raise ConfigurationError(
        f"experiment {experiment_id} did not become terminal within {timeout:.0f}s{detail}"
    )


def _sampling_vocab_size(config: ExternalConfig) -> int | None:
    """Read the sampler tokenizer's vocabulary size for chain filtering."""
    try:
        import pytrio

        service = pytrio.ServiceClient()
        sampling_client = service.create_sampling_client(base_model=config.model)
        tokenizer = sampling_client.get_tokenizer()
    except Exception as exc:
        raise ConfigurationError(
            f"cannot create the PyTRIO sampling tokenizer: {type(exc).__name__}: {exc}"
        ) from exc
    return tokenizer_vocab_size(tokenizer)


def _create_training_client(config: ExternalConfig) -> tuple[Any, Any]:
    """Create the one LoRA training client a multi-step run keeps alive."""
    try:
        import pytrio

        service = pytrio.ServiceClient()
        client = service.create_lora_training_client(
            base_model=config.model,
            rank=int(config.training.get("rank", 16)),
            seed=config.training.get("seed"),
        )
    except Exception as exc:
        raise ConfigurationError(
            f"cannot initialise PyTRIO training: {type(exc).__name__}: {exc}"
        ) from exc
    return pytrio, client


def _update_weights(
    sdk: Any,
    training_client: Any,
    config: ExternalConfig,
    batch: TrainingBatch,
) -> dict[str, Any]:
    try:
        optimizer = PyTRIOOptimizer(
            training_client,
            learning_rate=float(config.training.get("learning_rate", 1e-5)),
            max_examples=int(config.training.get("max_examples", 32)),
            max_sequence_tokens=int(config.training.get("max_sequence_tokens", 8192)),
            sdk=sdk,
        )
        return optimizer.update(batch).to_dict()
    except Exception as exc:
        raise ConfigurationError(
            f"PyTRIO go-distributed update failed: {type(exc).__name__}: {exc}"
        ) from exc


def _save_sampler(training_client: Any, name: str) -> str | None:
    try:
        saved = training_client.save_weights_for_sampler(name=name).result()
    except Exception as exc:
        raise ConfigurationError(
            f"PyTRIO sampler save failed: {type(exc).__name__}: {exc}"
        ) from exc
    return getattr(saved, "path", None)


def _push_sampler(
    sidecars: Sequence[Mapping[str, Any]],
    token: str,
    model_path: str,
) -> list[dict[str, Any]]:
    """Point every sidecar gateway at new sampler weights before the next step."""
    pushed: list[dict[str, Any]] = []
    for sidecar in sidecars:
        agent_url = str(sidecar.get("agent_url", "")).rstrip("/")
        if not agent_url:
            raise ConfigurationError("agent sidecar registration has no agent_url")
        url = f"{agent_url}/v1/admin/sampler"
        try:
            response = httpx.post(
                url,
                json={"model_path": model_path},
                headers=_headers(token),
                timeout=30.0,
            )
        except httpx.HTTPError as exc:
            raise ConfigurationError(
                f"cannot push sampler weights to {url}: {type(exc).__name__}: {exc}"
            ) from exc
        if response.status_code >= 400:
            raise ConfigurationError(
                f"sidecar rejected sampler weights: {response.status_code} {response.text.strip()}"
            )
        payload = response.json() if response.content else {}
        if not isinstance(payload, dict):
            payload = {}
        pushed.append({"agent_url": agent_url, **payload})
    return pushed


def _version() -> str:
    from trailrig import __version__

    return __version__
