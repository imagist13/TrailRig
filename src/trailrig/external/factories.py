"""Backend and reward construction shared by the CLI and distributed workers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trailrig.errors import ConfigurationError
from trailrig.external.config import ExternalConfig
from trailrig.external.rewards import (
    ExternalCounterReward,
    HostHumanEvalReward,
    HumanEvalReward,
    PiArtifactReward,
    SandboxHumanEvalReward,
    SandboxPytestReward,
)
from trailrig.external.sandbox_eval import locate_sandbox_binary
from trailrig.gateway.backends import (
    ChatModelBackend,
    PyTriOSamplingBackend,
    ScriptedCounterBackend,
)
from trailrig.plugins import load_plugin


def create_reward(config: ExternalConfig) -> Any:
    """Build the reward configured under ``external.reward``."""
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
    if kind == "sandbox_humaneval":
        configured = config.reward.get("sandbox_binary")
        try:
            binary = locate_sandbox_binary(str(configured) if configured else None)
        except FileNotFoundError as exc:
            raise ConfigurationError(str(exc)) from exc
        return SandboxHumanEvalReward(
            binary,
            timeout_seconds=int(config.reward.get("timeout_seconds", 15)),
            memory_bytes=int(config.reward.get("memory_bytes", 512 << 20)),
        )
    if kind == "sandbox_pytest":
        configured = config.reward.get("sandbox_binary")
        try:
            binary = locate_sandbox_binary(str(configured) if configured else None)
        except FileNotFoundError as exc:
            raise ConfigurationError(str(exc)) from exc
        return SandboxPytestReward(
            binary,
            timeout_seconds=int(config.reward.get("timeout_seconds", 30)),
            memory_bytes=int(config.reward.get("memory_bytes", 512 << 20)),
            pids=int(config.reward.get("pids", 128)),
            cpu_quota=int(config.reward.get("cpu_quota", 100000)),
            cpu_period=int(config.reward.get("cpu_period", 100000)),
            partial=bool(config.reward.get("partial", False)),
        )
    if kind == "python":
        plugin_class = config.reward.get("class")
        project_root = config.reward.get("project_root")
        if not isinstance(plugin_class, str) or not isinstance(project_root, str):
            raise ConfigurationError("python rewards require class and project_root")
        plugin = load_plugin(plugin_class, project_root=Path(project_root))
        if not callable(getattr(plugin, "score", None)):
            raise ConfigurationError(f"python reward {plugin_class!r} has no score() method")
        return plugin
    raise ConfigurationError(
        f"unsupported external reward {kind!r}; "
        "available: counter, files, humaneval, host_humaneval, "
        "sandbox_humaneval, sandbox_pytest, python"
    )


def create_backend(
    config: ExternalConfig,
    *,
    training: bool,
) -> tuple[ChatModelBackend, Any]:
    """Build the configured sampling backend and its optional training client."""
    kind = config.backend.get("kind")
    if kind == "scripted_counter":
        if training:
            raise ConfigurationError(
                "scripted_counter supports external-eval only; use a PyTRIO backend for training"
            )
        return ScriptedCounterBackend(), None
    if kind == "python":
        if training:
            raise ConfigurationError(
                "python model backends currently support sampling only; "
                "use backend.kind=pytrio for training"
            )
        plugin_class = config.backend.get("class")
        project_root = config.backend.get("project_root")
        if not isinstance(plugin_class, str) or not isinstance(project_root, str):
            raise ConfigurationError("python backends require class and project_root")
        plugin = load_plugin(plugin_class, project_root=Path(project_root))
        if not callable(getattr(plugin, "complete", None)):
            raise ConfigurationError(f"python backend {plugin_class!r} has no complete() method")
        return plugin, None
    if kind != "pytrio":
        raise ConfigurationError(
            f"unsupported external backend {kind!r}; available: scripted_counter, pytrio, python"
        )
    try:
        import pytrio

        service = pytrio.ServiceClient()
        model_path = config.backend.get("model_path")
        if training:
            training_client = service.create_lora_training_client(
                base_model=config.model,
                rank=int(config.training.get("rank", 16)),
                seed=config.training.get("seed"),
            )
            sampling_client = training_client.save_weights_and_get_sampling_client()
        else:
            training_client = None
            sampling_client = service.create_sampling_client(
                base_model=config.model,
                model_path=str(model_path) if model_path else None,
            )
        backend = PyTriOSamplingBackend(
            sampling_client,
            sampling_client.get_tokenizer(),
            str(model_path or config.model),
            enable_thinking=bool(config.backend.get("enable_thinking", False)),
            sdk=pytrio,
        )
        return backend, training_client
    except Exception as exc:
        raise ConfigurationError(
            f"cannot initialise external backend: {type(exc).__name__}: {exc}"
        ) from exc
