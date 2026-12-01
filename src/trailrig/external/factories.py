"""Backend and reward construction shared by the CLI and distributed workers."""

from __future__ import annotations

from typing import Any

from trailrig.errors import ConfigurationError
from trailrig.external.config import ExternalConfig
from trailrig.external.rewards import (
    ExternalCounterReward,
    HostHumanEvalReward,
    HumanEvalReward,
    PiArtifactReward,
)
from trailrig.gateway.backends import (
    ChatModelBackend,
    PyTriOSamplingBackend,
    ScriptedCounterBackend,
)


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
    raise ConfigurationError(
        f"unsupported external reward {kind!r}; "
        "available: counter, files, humaneval, host_humaneval"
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
    if kind != "pytrio":
        raise ConfigurationError(
            f"unsupported external backend {kind!r}; available: scripted_counter, pytrio"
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
