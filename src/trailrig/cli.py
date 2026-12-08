"""Command-line entry point for TrailRig."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from trailrig import __version__
from trailrig.actors.json_action import JsonActionParser
from trailrig.actors.scripted import ScriptedCounterActor
from trailrig.config import TrailRigConfig
from trailrig.contracts import Message, Prompt, SamplingParams, to_jsonable
from trailrig.errors import ConfigurationError
from trailrig.external.config import ExternalConfig
from trailrig.external.contracts import (
    ExternalHarnessEngine,
    ExternalRolloutBatch,
)
from trailrig.external.factories import create_backend, create_reward
from trailrig.external.runner import LocalHarnessRunner
from trailrig.external.trainer import HarnessGRPOTrainer
from trailrig.gateway.backends import (
    ChatModelBackend,
    PyTriOSamplingBackend,
)
from trailrig.gateway.server import ModelGateway
from trailrig.harness.counter import CounterHarness
from trailrig.integrations.pytrio_backend import PyTriOActor, PyTRIOOptimizer
from trailrig.provenance import collect_provenance
from trailrig.rewards.counter import CounterReward
from trailrig.rollouts.engine import RolloutBatch, RolloutEngine
from trailrig.storage import RunStore
from trailrig.tasks import JsonTaskSource
from trailrig.tracking import build_metrics_sink
from trailrig.tracking.factory import prefixed
from trailrig.trainers.grpo import DryRunOptimizer, GRPOTrainer, TrainingBatch


def command_version(args: argparse.Namespace) -> int:
    del args
    print(__version__)
    return 0


def command_init(args: argparse.Namespace) -> int:
    from trailrig.developer.service import init_project

    path = init_project(args.directory, name=args.name)
    print(
        json.dumps(
            {
                "project_dir": str(path),
                "config": str(path / "trailrig.yaml"),
                "next": f"cd {path} && trailrig dev",
            },
            indent=2,
        )
    )
    return 0


def command_doctor(args: argparse.Namespace) -> int:
    from trailrig.developer.service import doctor_payload, format_doctor

    payload = doctor_payload(args.config)
    print(json.dumps(payload, indent=2) if args.json else format_doctor(payload))
    return 0 if payload["ok"] else 1


def command_dev(args: argparse.Namespace) -> int:
    from trailrig.developer.service import run_development

    payload = run_development(
        Path(args.config),
        task_id=args.task_id,
        max_tasks=args.max_tasks,
    )
    print(json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2))
    return 0


def command_inspect(args: argparse.Namespace) -> int:
    from trailrig.developer.service import format_inspection, inspect_run_data

    payload = inspect_run_data(Path(args.run_dir))
    print(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2)
        if args.json
        else format_inspection(payload)
    )
    return 0


def command_run(args: argparse.Namespace) -> int:
    from trailrig.developer.service import run_application

    payload = run_application(
        Path(args.config),
        train=False,
        task_id=args.task_id,
        max_tasks=args.max_tasks,
        workers=args.workers,
        capacity=args.capacity,
        runtime_mode=args.runtime,
    )
    print(json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2))
    return 0


def _selected_training_config(value: str | None, legacy_default: str) -> Path:
    if value:
        return Path(value).resolve()
    developer = Path("trailrig.yaml")
    return developer.resolve() if developer.is_file() else Path(legacy_default).resolve()


def _run_developer_application(
    args: argparse.Namespace,
    *,
    path: Path,
    train: bool,
) -> int:
    from trailrig.developer.service import run_application

    payload = run_application(
        path,
        train=train,
        task_id=getattr(args, "task_id", None),
        max_tasks=getattr(args, "max_tasks", None),
        steps=getattr(args, "steps", None) or 1,
        save_every=getattr(args, "save_every", None),
        seed=getattr(args, "seed", None),
        workers=getattr(args, "workers", None),
        capacity=getattr(args, "capacity", None),
        runtime_mode=getattr(args, "runtime", None),
    )
    print(json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2))
    return 0


def build_engine(config: TrailRigConfig) -> tuple[RolloutEngine, Sequence]:
    actor_kind = config.actor.get("kind")
    if actor_kind != "scripted_counter":
        raise ConfigurationError(
            f"unsupported actor kind {actor_kind!r}; available: scripted_counter"
        )
    reward_kind = config.reward.get("kind")
    if reward_kind != "counter":
        raise ConfigurationError(f"unsupported reward kind {reward_kind!r}; available: counter")

    tasks = JsonTaskSource.from_file(config.task_file).tasks
    engine = RolloutEngine(
        actor=ScriptedCounterActor(error_every=int(config.actor.get("error_every", 0))),
        harness_factory=CounterHarness,
        action_parser=JsonActionParser(),
        reward=CounterReward(),
        max_steps=config.max_steps,
    )
    return engine, tasks


def collect(config: TrailRigConfig) -> tuple[RolloutBatch, RunStore]:
    engine, tasks = build_engine(config)
    batch = engine.collect(
        tasks,
        group_size=config.group_size,
        sampling=SamplingParams(
            temperature=config.temperature,
            top_p=config.top_p,
        ),
    )
    store = RunStore.create(config.output_dir, config.run_name)
    store.write_config(config.to_dict())
    store.write_rollout(batch)
    for episode in batch.episodes:
        store.write_episode(episode)
    return batch, store


def command_eval(args: argparse.Namespace) -> int:
    path = _selected_training_config(args.config, "configs/mini_tool.json")
    if path.suffix.lower() in (".yaml", ".yml"):
        return _run_developer_application(args, path=path, train=False)
    config = TrailRigConfig.load(path)
    batch, store = collect(config)
    print(json.dumps({"run_dir": str(store.run_dir), "summary": batch.summary}, indent=2))
    return 0


def command_train(args: argparse.Namespace) -> int:
    path = _selected_training_config(args.config, "configs/mini_tool.json")
    if path.suffix.lower() in (".yaml", ".yml"):
        return _run_developer_application(args, path=path, train=True)
    config = TrailRigConfig.load(path)
    algorithm = config.training.get("algorithm")
    if algorithm != "grpo":
        raise ConfigurationError(f"unsupported training algorithm {algorithm!r}; available: grpo")
    batch, store = collect(config)
    optimizer = DryRunOptimizer()
    trainer = GRPOTrainer(
        optimizer,
        normalize_std=bool(config.training.get("normalize_std", True)),
        advantage_epsilon=float(config.training.get("advantage_epsilon", 1e-6)),
    )
    prepared = trainer.prepare(batch)
    stats = trainer.update(batch)
    store.write_json(
        "training/batch.json",
        {
            "group_reward_means": prepared.group_reward_means,
            "metadata": prepared.metadata,
        },
    )
    store.append_jsonl(
        "training/examples.jsonl",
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
            for example in prepared.examples
        ),
    )
    payload = {
        "run_dir": str(store.run_dir),
        "rollout": batch.summary,
        "update": stats.to_dict(),
        "note": "dry-run optimizer validates the training batch; it does not update weights",
    }
    store.write_json("training/summary.json", payload)
    print(json.dumps(to_jsonable(payload), indent=2))
    return 0


def command_replay(args: argparse.Namespace) -> int:
    path = Path(args.episode).resolve()
    try:
        episode: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"cannot read episode {path}: {exc}") from exc
    summary = {
        "episode_id": episode.get("id"),
        "task_id": episode.get("task", {}).get("id"),
        "success": episode.get("success"),
        "reward": episode.get("total_reward"),
        "exit_reason": episode.get("exit_reason"),
        "turns": [
            {
                "index": turn.get("index"),
                "action": turn.get("action", {}).get("name"),
                "arguments": turn.get("action", {}).get("arguments"),
                "observation": turn.get("step", {}).get("observation", {}).get("content"),
                "ok": turn.get("step", {}).get("tool_result", {}).get("ok"),
            }
            for turn in episode.get("turns", [])
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def command_pytrio_doctor(args: argparse.Namespace) -> int:
    try:
        import pytrio
    except ImportError:
        payload = {
            "installed": False,
            "api_key_environment": "missing",
            "install": "pip install -e '.[pytrio]'",
        }
        print(json.dumps(payload, indent=2))
        return 1

    payload: dict[str, Any] = {
        "installed": True,
        "module": str(getattr(pytrio, "__file__", "")),
        "api_key_environment": "set" if os.getenv("PYTRIO_API_KEY") else "missing",
    }
    if args.connect:
        try:
            service = pytrio.ServiceClient()
            payload["connected"] = True
            payload["supported_models"] = list(service.get_supported_models())
        except Exception as exc:
            payload["connected"] = False
            payload["connection_error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(to_jsonable(payload), indent=2))
    return 0 if payload.get("connected", True) else 1


def command_pytrio_smoke(args: argparse.Namespace) -> int:
    try:
        actor = PyTriOActor.connect(args.model)
        prompt = Prompt(
            (
                Message("system", "Reply concisely."),
                Message("user", args.prompt),
            ),
            task_id="pytrio-smoke",
        )
        completion = actor.generate(
            [prompt],
            SamplingParams(
                temperature=args.temperature,
                top_p=0.95,
                max_tokens=args.max_tokens,
            ),
        )[0]
    except Exception as exc:
        raise ConfigurationError(f"PyTRIO smoke test failed: {type(exc).__name__}: {exc}") from exc

    payload = {
        "model": args.model,
        "text": completion.text,
        "prompt_tokens": len(completion.prompt_token_ids),
        "response_tokens": len(completion.response_token_ids),
        "mean_logprob": (
            sum(completion.response_logprobs) / len(completion.response_logprobs)
            if completion.response_logprobs
            else None
        ),
        "usage": dict(completion.usage),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def command_pytrio_counter_rl(args: argparse.Namespace) -> int:
    try:
        import pytrio

        service = pytrio.ServiceClient()
        training_client = service.create_lora_training_client(
            base_model=args.model,
            rank=args.rank,
            seed=args.seed,
        )
        sampling_client = training_client.save_weights_and_get_sampling_client()
        tokenizer = sampling_client.get_tokenizer()
    except Exception as exc:
        raise ConfigurationError(
            f"cannot initialise PyTRIO training: {type(exc).__name__}: {exc}"
        ) from exc

    tasks = JsonTaskSource.from_file(Path(args.task_file).resolve()).tasks[: args.max_tasks]
    actor = PyTriOActor(
        sampling_client,
        tokenizer,
        args.model,
        enable_thinking=args.enable_thinking,
        sdk=pytrio,
    )
    engine = RolloutEngine(
        actor=actor,
        harness_factory=CounterHarness,
        action_parser=JsonActionParser(),
        reward=CounterReward(),
        max_steps=args.max_steps,
    )
    rollout = engine.collect(
        tasks,
        group_size=args.group_size,
        sampling=SamplingParams(
            temperature=args.temperature,
            top_p=0.95,
            max_tokens=args.max_tokens,
            seed=args.seed,
        ),
    )

    run_name = args.run_name or f"pytrio-counter-{datetime.now():%Y%m%d-%H%M%S}"
    store = RunStore.create(Path(args.output_dir).resolve(), run_name)
    store.write_config({key: value for key, value in vars(args).items() if key != "handler"})
    store.write_rollout(rollout)
    for episode in rollout.episodes:
        store.write_episode(episode)

    optimizer = PyTRIOOptimizer(
        training_client,
        learning_rate=args.learning_rate,
        max_examples=args.max_examples,
        max_sequence_tokens=args.max_sequence_tokens,
        sdk=pytrio,
    )
    prepared = GRPOTrainer(optimizer).prepare(rollout)
    has_signal = any(abs(example.advantage) > 1e-12 for example in prepared.examples)
    payload: dict[str, Any] = {
        "run_dir": str(store.run_dir),
        "rollout": rollout.summary,
        "groups": prepared.group_reward_means,
        "examples": len(prepared.examples),
        "has_learning_signal": has_signal,
    }
    if has_signal:
        try:
            stats = optimizer.update(prepared)
            checkpoint = training_client.save_weights_for_sampler(
                name=f"{run_name}-step-1"
            ).result()
            payload["update"] = stats.to_dict()
            payload["checkpoint_path"] = getattr(checkpoint, "path", None)
        except Exception as exc:
            raise ConfigurationError(
                f"PyTRIO training update failed: {type(exc).__name__}: {exc}"
            ) from exc
    else:
        payload["update"] = None
        payload["note"] = "all sampled trajectories had the same reward; no update was sent"

    store.write_json("training/summary.json", payload)
    print(json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2))
    return 0


def _external_tasks(config: ExternalConfig) -> Sequence:
    tasks = JsonTaskSource.from_file(config.task_file).tasks
    if config.task_split:
        tasks = tuple(task for task in tasks if task.metadata.get("split") == config.task_split)
    if config.max_tasks is not None:
        tasks = tuple(tasks[: config.max_tasks])
    if not tasks:
        raise ConfigurationError(
            f"no tasks matched split {config.task_split!r} in {config.task_file}"
        )
    return tasks


def _external_provenance(
    config: ExternalConfig,
    store: RunStore,
    *,
    extra: dict[str, Any] | None = None,
) -> None:
    store.write_json(
        "provenance.json",
        collect_provenance(
            project_root=Path.cwd().resolve(),
            task_file=config.task_file,
            extra={
                "model": config.model,
                "backend": dict(config.backend),
                "harness": config.harness.name,
                "task_split": config.task_split,
                **(extra or {}),
            },
        ),
    )


def _tracking_config(config: ExternalConfig) -> dict[str, Any]:
    return {
        "trailrig_version": __version__,
        "model": config.model,
        "harness": config.harness.name,
        "task_split": config.task_split,
        "group_size": config.group_size,
        "backend": config.backend,
        "training": config.training,
        "reward": config.reward,
    }


def _run_external_rollout(
    config: ExternalConfig,
    backend: ChatModelBackend,
    store: RunStore,
    tasks: Sequence,
    *,
    prefix: str | None = None,
) -> ExternalRolloutBatch:
    with ModelGateway(backend, max_turns=config.harness.max_turns) as gateway:
        runner = LocalHarnessRunner(
            gateway=gateway,
            spec=config.harness,
            output_dir=store.run_dir / (prefix or "harness_sessions"),
            model=config.model,
        )
        engine = ExternalHarnessEngine(runner, create_reward(config))
        rollout = engine.collect(tasks, group_size=config.group_size)
    store.write_external_rollout(rollout, prefix=prefix)
    return rollout


def _collect_external(
    config: ExternalConfig,
    *,
    training: bool,
) -> tuple[ExternalRolloutBatch, RunStore, Any]:
    backend, training_client = create_backend(config, training=training)
    tasks = _external_tasks(config)
    store = RunStore.create(config.output_dir, config.run_name)
    store.write_config(config.to_dict())
    _external_provenance(config, store)
    rollout = _run_external_rollout(config, backend, store, tasks)
    return rollout, store, training_client


def command_external_eval(args: argparse.Namespace) -> int:
    config = ExternalConfig.load(Path(args.config).resolve())
    overrides: dict[str, Any] = {}
    if args.model_path:
        overrides["backend"] = {**config.backend, "model_path": args.model_path}
    if args.split:
        overrides["task_split"] = args.split
    if args.max_tasks is not None:
        overrides["max_tasks"] = args.max_tasks
    config = replace(config, **overrides)
    rollout, store, _ = _collect_external(config, training=False)
    sink = build_metrics_sink(
        store,
        tracking=config.tracking,
        run_config=_tracking_config(config),
    )
    sink.log(prefixed("eval", rollout.summary), step=0)
    sink.finish()
    print(json.dumps({"run_dir": str(store.run_dir), "summary": rollout.summary}, indent=2))
    return 0


def command_external_train(args: argparse.Namespace) -> int:
    config = ExternalConfig.load(Path(args.config).resolve())
    if args.model_path:
        raise ConfigurationError(
            "external-train model_path continuation is not supported; "
            "multi-step training keeps one TrainingClient and refreshes sampler weights"
        )
    if config.backend.get("kind") != "pytrio":
        raise ConfigurationError("external-train requires backend.kind=pytrio")
    overrides: dict[str, Any] = {}
    if args.split:
        overrides["task_split"] = args.split
    if args.max_tasks is not None:
        overrides["max_tasks"] = args.max_tasks
    config = replace(config, **overrides)
    steps = int(args.steps or config.training.get("steps", 1))
    if steps < 1:
        raise ConfigurationError("training steps must be positive")
    save_every = int(args.save_every or config.training.get("save_every", steps))
    if save_every < 1:
        raise ConfigurationError("save_every must be positive")
    seed = args.seed if args.seed is not None else config.training.get("seed")
    if seed is not None:
        config = replace(config, training={**config.training, "seed": seed})

    tasks = _external_tasks(config)
    store = RunStore.create(config.output_dir, config.run_name)
    store.write_config(config.to_dict())
    _external_provenance(
        config,
        store,
        extra={"seed": seed, "steps": steps, "save_every": save_every},
    )
    sink = build_metrics_sink(
        store,
        tracking=config.tracking,
        run_config=_tracking_config(config),
    )
    try:
        import pytrio

        service = pytrio.ServiceClient()
        training_client = service.create_lora_training_client(
            base_model=config.model,
            rank=int(config.training.get("rank", 16)),
            seed=seed,
        )
    except Exception as exc:
        raise ConfigurationError(
            f"cannot initialise PyTRIO training: {type(exc).__name__}: {exc}"
        ) from exc

    step_summaries: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    for step in range(1, steps + 1):
        sampling_client = training_client.save_weights_and_get_sampling_client()
        backend = PyTriOSamplingBackend(
            sampling_client,
            sampling_client.get_tokenizer(),
            config.model,
            enable_thinking=bool(config.backend.get("enable_thinking", False)),
            sdk=pytrio,
        )
        trainer = HarnessGRPOTrainer(
            normalize_std=bool(config.training.get("normalize_std", True)),
            advantage_epsilon=float(config.training.get("advantage_epsilon", 1e-6)),
            vocab_size=backend.vocab_size,
        )
        prefix = f"steps/{step:04d}"
        rollout = _run_external_rollout(config, backend, store, tasks, prefix=prefix)
        prepared = trainer.prepare(rollout)
        trainable = TrainingBatch(
            examples=tuple(
                example for example in prepared.examples if abs(example.advantage) > 1e-12
            ),
            group_reward_means=prepared.group_reward_means,
            metadata={
                **prepared.metadata,
                "step": step,
                "trainable_examples": sum(
                    abs(example.advantage) > 1e-12 for example in prepared.examples
                ),
                "filtered_zero_advantage_examples": sum(
                    abs(example.advantage) <= 1e-12 for example in prepared.examples
                ),
            },
        )
        store.write_json(
            f"{prefix}/training/batch.json",
            {
                "group_reward_means": trainable.group_reward_means,
                "metadata": trainable.metadata,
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

        step_payload: dict[str, Any] = {
            "step": step,
            "rollout": rollout.summary,
            "groups": prepared.group_reward_means,
            "examples": len(prepared.examples),
            "trainable_examples": len(trainable.examples),
            "sequence_modes": prepared.metadata["sequence_modes"],
            "update": None,
        }
        if trainable.examples:
            try:
                optimizer = PyTRIOOptimizer(
                    training_client,
                    learning_rate=float(config.training.get("learning_rate", 1e-5)),
                    max_examples=int(config.training.get("max_examples", 32)),
                    max_sequence_tokens=int(config.training.get("max_sequence_tokens", 8192)),
                    sdk=pytrio,
                )
                step_payload["update"] = optimizer.update(trainable).to_dict()
            except Exception as exc:
                raise ConfigurationError(
                    f"external harness step {step} failed: {type(exc).__name__}: {exc}"
                ) from exc
        else:
            step_payload["note"] = "no non-zero-advantage samples; weights unchanged"

        if step % save_every == 0 or step == steps:
            saved = training_client.save_weights_for_sampler(
                name=f"{store.run_dir.name}-step-{step}"
            ).result()
            checkpoint = {
                "step": step,
                "path": getattr(saved, "path", None),
            }
            checkpoints.append(checkpoint)
            step_payload["checkpoint"] = checkpoint

        store.write_json(f"{prefix}/training/summary.json", step_payload)
        sink.log(
            {
                **prefixed("rollout", step_payload["rollout"]),
                **prefixed(
                    "train",
                    step_payload["update"] if step_payload["update"] is not None else {},
                ),
                "train/trainable_examples": step_payload["trainable_examples"],
                "train/step": step,
            },
            step=step,
        )
        step_summaries.append(step_payload)

    payload: dict[str, Any] = {
        "run_dir": str(store.run_dir),
        "steps": steps,
        "seed": seed,
        "task_split": config.task_split,
        "checkpoints": checkpoints,
        "step_summaries": step_summaries,
    }
    store.write_json("training/summary.json", payload)
    sink.log(
        {
            "run/steps": steps,
            "run/checkpoints": len(checkpoints),
            "run/seed": seed if seed is not None else -1,
        },
        step=steps + 1,
    )
    sink.finish()
    print(json.dumps(to_jsonable(payload), indent=2))
    return 0


def command_agent(args: argparse.Namespace) -> int:
    """Run the Python sidecar a Go worker calls for plans and scoring."""
    import signal
    import threading

    from trailrig.agent.server import AgentSidecar

    config = ExternalConfig.load(Path(args.config).resolve())
    admin_token = (
        args.token if args.token is not None else os.environ.get("TRAILRIG_AGENT_TOKEN", "")
    )
    gateway_token = (
        args.gateway_token
        if args.gateway_token is not None
        else os.environ.get("TRAILRIG_GATEWAY_TOKEN", "trailrig-local")
    )
    sidecar = AgentSidecar(
        config,
        results_dir=Path(args.results_dir).resolve() if args.results_dir else None,
        host=args.host,
        port=args.port,
        gateway_port=args.gateway_port,
        gateway_token=gateway_token,
        admin_token=admin_token,
    )
    sidecar.start()
    payload = {
        "pid": os.getpid(),
        "agent_url": sidecar.agent_url,
        "gateway_url": sidecar.gateway_url,
        "results_dir": str(sidecar.results_dir),
    }
    if args.ready_file:
        ready_file = Path(args.ready_file).resolve()
        ready_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = ready_file.with_name(f".{ready_file.name}.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, ready_file)
    print(json.dumps(payload, indent=2), flush=True)

    stop = threading.Event()

    def handle_signal(signum: int, frame: object) -> None:
        del signum, frame
        stop.set()

    previous: dict[int, Any] = {}
    for name in ("SIGINT", "SIGTERM"):
        number = getattr(signal, name, None)
        if number is None:
            continue
        try:
            previous[number] = signal.signal(number, handle_signal)
        except (OSError, ValueError):
            continue
    try:
        stop.wait()
    finally:
        sidecar.stop()
        for number, handler in previous.items():
            signal.signal(number, handler)
    return 0


def command_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from trailrig.control.api import create_app
    except ImportError as exc:
        raise ConfigurationError(
            "control plane dependencies are missing; install with: pip install -e '.[server]'"
        ) from exc
    app = create_app(Path(args.store).resolve())
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def command_worker(args: argparse.Namespace) -> int:
    try:
        from trailrig.control.worker import run_worker
    except ImportError as exc:
        raise ConfigurationError(
            "worker dependencies are missing; install with: pip install -e '.[server]'"
        ) from exc
    run_worker(
        coordinator=args.coordinator,
        config_path=Path(args.config).resolve(),
        worker_id=args.worker_id,
        capacity=args.capacity,
        output_dir=Path(args.output_dir).resolve() if args.output_dir else None,
        max_jobs=args.max_jobs,
        poll_seconds=args.poll_seconds,
        model_path=args.model_path,
    )
    return 0


def command_distributed_smoke(args: argparse.Namespace) -> int:
    try:
        from trailrig.control.distributed import run_distributed_smoke
    except ImportError as exc:
        raise ConfigurationError(
            "distributed dependencies are missing; install with: pip install -e '.[server]'"
        ) from exc
    payload = run_distributed_smoke(
        config_path=Path(args.config).resolve(),
        workers=args.workers,
        max_tasks=args.max_tasks,
        split=args.split,
        timeout_seconds=args.timeout_seconds,
        train=not args.no_train,
        model_path=args.model_path,
        task_id=args.task_id,
        group_size=args.group_size,
    )
    print(json.dumps(to_jsonable(payload), indent=2))
    return 0


def command_go_distributed(args: argparse.Namespace) -> int:
    """Run the external harness on the Go static-shard sandbox runtime."""
    from trailrig.control.go_distributed import run_go_distributed

    payload = run_go_distributed(
        config_path=Path(args.config).resolve(),
        workers=args.workers,
        max_tasks=args.max_tasks,
        split=args.split,
        timeout_seconds=args.timeout_seconds,
        train=not args.no_train,
        model_path=args.model_path,
        task_id=args.task_id,
        group_size=args.group_size,
        steps=args.steps,
        save_every=args.save_every,
        seed=args.seed,
        capacity=args.capacity,
        go_dir=Path(args.go_dir).resolve() if args.go_dir else None,
        bin_dir=Path(args.bin_dir).resolve() if args.bin_dir else None,
        control_binary=args.control_binary,
        worker_binary=args.worker_binary,
        state_dir=Path(args.state_dir).resolve() if args.state_dir else None,
        userns=args.userns,
        cgroup_root=args.cgroup_root,
        output_dir=Path(args.output_dir).resolve() if args.output_dir else None,
        run_name=args.run_name,
    )
    print(json.dumps(to_jsonable(payload), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trailrig",
        description="Harness-first reinforcement learning for LLM agents.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    version_parser = subparsers.add_parser("version", help="print the TrailRig version")
    version_parser.set_defaults(handler=command_version)

    init_parser = subparsers.add_parser(
        "init",
        help="create a self-contained developer project",
    )
    init_parser.add_argument("directory")
    init_parser.add_argument("--name", help="project name (default: directory name)")
    init_parser.set_defaults(handler=command_init)

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="check core, optional, and project configuration",
    )
    doctor_parser.add_argument("--config", help="validate a trailrig.yaml file")
    doctor_parser.add_argument("--json", action="store_true")
    doctor_parser.set_defaults(handler=command_doctor)

    dev_parser = subparsers.add_parser(
        "dev",
        help="run a developer project without PyTRIO or the Go runtime",
    )
    dev_parser.add_argument("--config", default="trailrig.yaml")
    dev_parser.add_argument("--task-id")
    dev_parser.add_argument("--max-tasks", type=int)
    dev_parser.set_defaults(handler=command_dev)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="inspect a saved developer or experiment run",
    )
    inspect_parser.add_argument("run_dir")
    inspect_parser.add_argument("--json", action="store_true")
    inspect_parser.set_defaults(handler=command_inspect)

    run_parser = subparsers.add_parser(
        "run",
        help="run the project on the configured real runtime, without training",
    )
    run_parser.add_argument("--config", default="trailrig.yaml")
    run_parser.add_argument("--task-id")
    run_parser.add_argument("--max-tasks", type=int)
    run_parser.add_argument("--workers", type=int)
    run_parser.add_argument("--capacity", type=int)
    run_parser.add_argument("--runtime", choices=("local", "sandbox"))
    run_parser.set_defaults(handler=command_run)

    eval_parser = subparsers.add_parser("eval", help="collect and score rollouts")
    eval_parser.add_argument("--config")
    eval_parser.add_argument("--task-id")
    eval_parser.add_argument("--max-tasks", type=int)
    eval_parser.add_argument("--workers", type=int)
    eval_parser.add_argument("--capacity", type=int)
    eval_parser.add_argument("--runtime", choices=("local", "sandbox"))
    eval_parser.set_defaults(handler=command_eval)

    train_parser = subparsers.add_parser(
        "train",
        help="prepare a GRPO batch and run the configured optimizer adapter",
    )
    train_parser.add_argument("--config")
    train_parser.add_argument("--task-id")
    train_parser.add_argument("--max-tasks", type=int)
    train_parser.add_argument("--steps", type=int)
    train_parser.add_argument("--save-every", type=int)
    train_parser.add_argument("--seed", type=int)
    train_parser.add_argument("--workers", type=int)
    train_parser.add_argument("--capacity", type=int)
    train_parser.add_argument("--runtime", choices=("local", "sandbox"))
    train_parser.set_defaults(handler=command_train)

    replay_parser = subparsers.add_parser("replay", help="inspect one saved episode")
    replay_parser.add_argument("episode")
    replay_parser.set_defaults(handler=command_replay)

    doctor_parser = subparsers.add_parser(
        "pytrio-doctor",
        help="check the optional PyTRIO SDK, credentials, and connection",
    )
    doctor_parser.add_argument("--connect", action="store_true")
    doctor_parser.set_defaults(handler=command_pytrio_doctor)

    smoke_parser = subparsers.add_parser(
        "pytrio-smoke",
        help="run one small PyTRIO inference request",
    )
    smoke_parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    smoke_parser.add_argument("--prompt", default="What is 2 + 2? Answer with the number.")
    smoke_parser.add_argument("--max-tokens", type=int, default=32)
    smoke_parser.add_argument("--temperature", type=float, default=0.0)
    smoke_parser.set_defaults(handler=command_pytrio_smoke)

    counter_parser = subparsers.add_parser(
        "pytrio-counter-rl",
        help="run a minimal real PyTRIO GRPO update on Counter tasks",
    )
    counter_parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    counter_parser.add_argument("--task-file", default="tasks/mini_tool.json")
    counter_parser.add_argument("--max-tasks", type=int, default=1)
    counter_parser.add_argument("--group-size", type=int, default=4)
    counter_parser.add_argument("--max-steps", type=int, default=3)
    counter_parser.add_argument("--max-tokens", type=int, default=128)
    counter_parser.add_argument("--temperature", type=float, default=0.8)
    counter_parser.add_argument("--learning-rate", type=float, default=1e-5)
    counter_parser.add_argument("--rank", type=int, default=16)
    counter_parser.add_argument("--seed", type=int, default=42)
    counter_parser.add_argument("--max-examples", type=int, default=32)
    counter_parser.add_argument("--max-sequence-tokens", type=int, default=4096)
    counter_parser.add_argument("--enable-thinking", action="store_true")
    counter_parser.add_argument("--output-dir", default="runs")
    counter_parser.add_argument("--run-name")
    counter_parser.set_defaults(handler=command_pytrio_counter_rl)

    external_eval_parser = subparsers.add_parser(
        "external-eval",
        help="run tasks through an unchanged external harness and model gateway",
    )
    external_eval_parser.add_argument("--config", default="configs/external_counter.json")
    external_eval_parser.add_argument(
        "--model-path",
        help="optional PyTRIO checkpoint path for base model + adapter",
    )
    external_eval_parser.add_argument(
        "--split",
        choices=("train", "dev", "test"),
        help="restrict tasks by metadata.split",
    )
    external_eval_parser.add_argument("--max-tasks", type=int)
    external_eval_parser.set_defaults(handler=command_external_eval)

    external_train_parser = subparsers.add_parser(
        "external-train",
        help="train from external-harness model calls captured by the gateway",
    )
    external_train_parser.add_argument("--config", default="configs/external_counter_pytrio.json")
    external_train_parser.add_argument(
        "--model-path",
        help="optional PyTRIO checkpoint to continue training",
    )
    external_train_parser.add_argument(
        "--split",
        choices=("train", "dev", "test"),
        help="restrict tasks by metadata.split",
    )
    external_train_parser.add_argument("--max-tasks", type=int)
    external_train_parser.add_argument("--steps", type=int)
    external_train_parser.add_argument("--save-every", type=int)
    external_train_parser.add_argument("--seed", type=int)
    external_train_parser.set_defaults(handler=command_external_train)

    agent_parser = subparsers.add_parser(
        "agent",
        help="start the Python agent sidecar used by Go sandbox workers",
    )
    agent_parser.add_argument("--config", default="configs/external_counter.json")
    agent_parser.add_argument("--host", default="127.0.0.1")
    agent_parser.add_argument("--port", type=int, default=0)
    agent_parser.add_argument("--gateway-port", type=int, default=0)
    agent_parser.add_argument(
        "--token",
        help="admin token for Go workers (default: TRAILRIG_AGENT_TOKEN)",
    )
    agent_parser.add_argument(
        "--gateway-token",
        help="model gateway API key (default: TRAILRIG_GATEWAY_TOKEN or trailrig-local)",
    )
    agent_parser.add_argument("--results-dir")
    agent_parser.add_argument("--ready-file", help="write the bound URLs here once serving")
    agent_parser.set_defaults(handler=command_agent)

    serve_parser = subparsers.add_parser("serve", help="start the TrailRig control plane")
    serve_parser.add_argument("--store", default="runs/control.sqlite3")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8765)
    serve_parser.add_argument("--log-level", default="info")
    serve_parser.set_defaults(handler=command_serve)

    worker_parser = subparsers.add_parser("worker", help="start a pull-based episode worker")
    worker_parser.add_argument("--coordinator", required=True)
    worker_parser.add_argument("--config", required=True)
    worker_parser.add_argument("--worker-id", required=True)
    worker_parser.add_argument("--capacity", type=int, default=1)
    worker_parser.add_argument("--output-dir")
    worker_parser.add_argument("--max-jobs", type=int)
    worker_parser.add_argument("--poll-seconds", type=float, default=1.0)
    worker_parser.add_argument("--model-path")
    worker_parser.set_defaults(handler=command_worker)

    distributed_parser = subparsers.add_parser(
        "distributed-smoke",
        help="run a real two-worker Pi/PyTRIO experiment",
    )
    distributed_parser.add_argument("--config", required=True)
    distributed_parser.add_argument("--workers", type=int, default=2)
    distributed_parser.add_argument("--max-tasks", type=int, default=1)
    distributed_parser.add_argument("--split", choices=("train", "dev", "test"))
    distributed_parser.add_argument("--timeout-seconds", type=float, default=900)
    distributed_parser.add_argument("--no-train", action="store_true")
    distributed_parser.add_argument("--model-path")
    distributed_parser.add_argument("--task-id")
    distributed_parser.add_argument("--group-size", type=int)
    distributed_parser.set_defaults(handler=command_distributed_smoke)

    go_distributed_parser = subparsers.add_parser(
        "go-distributed",
        help="run an external-harness experiment on the Go static-shard runtime",
    )
    go_distributed_parser.add_argument("--config", required=True)
    go_distributed_parser.add_argument("--workers", type=int, default=2)
    go_distributed_parser.add_argument("--max-tasks", type=int)
    go_distributed_parser.add_argument("--split", choices=("train", "dev", "test"))
    go_distributed_parser.add_argument("--timeout-seconds", type=float, default=900)
    go_distributed_parser.add_argument("--no-train", action="store_true")
    go_distributed_parser.add_argument(
        "--model-path",
        help="optional PyTRIO checkpoint for sampling (requires --no-train)",
    )
    go_distributed_parser.add_argument("--task-id")
    go_distributed_parser.add_argument("--group-size", type=int)
    go_distributed_parser.add_argument(
        "--steps",
        type=int,
        default=1,
        help="roll out and train repeatedly, refreshing sampler weights between steps",
    )
    go_distributed_parser.add_argument(
        "--save-every",
        type=int,
        help="save and hot-swap sampler weights every N steps (default: the last step)",
    )
    go_distributed_parser.add_argument(
        "--seed",
        type=int,
        help="override training.seed for this run",
    )
    go_distributed_parser.add_argument("--capacity", type=int, default=1)
    go_distributed_parser.add_argument("--go-dir", help="Go module directory (default: go/)")
    go_distributed_parser.add_argument("--bin-dir", help="directory holding the Go binaries")
    go_distributed_parser.add_argument("--control-binary", help="path to trailrigd")
    go_distributed_parser.add_argument("--worker-binary", help="path to trailrig-worker")
    go_distributed_parser.add_argument("--state-dir", help="sandbox/image cache directory")
    go_distributed_parser.add_argument(
        "--userns",
        action="store_true",
        help="map sandbox root to an unprivileged host user",
    )
    go_distributed_parser.add_argument("--cgroup-root", help="cgroup v2 mount")
    go_distributed_parser.add_argument("--output-dir")
    go_distributed_parser.add_argument("--run-name")
    go_distributed_parser.set_defaults(handler=command_go_distributed)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except ConfigurationError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
