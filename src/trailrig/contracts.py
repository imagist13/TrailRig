"""Stable data contracts shared by actors, harnesses, rollouts, and trainers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

JsonDict = dict[str, Any]


def utc_now() -> str:
    """Return a timezone-aware ISO-8601 timestamp."""
    return datetime.now(UTC).isoformat()


def to_jsonable(value: Any) -> Any:
    """Convert TrailRig contract values into JSON-compatible values."""
    if is_dataclass(value):
        return to_jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


@dataclass(frozen=True, slots=True)
class Task:
    """A static task definition that can be evaluated or sampled repeatedly."""

    id: str
    instruction: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    seed: int | None = None


@dataclass(frozen=True, slots=True)
class Message:
    """A single chat message."""

    role: str
    content: str
    name: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Prompt:
    """The complete context sent to an actor for one model call."""

    messages: tuple[Message, ...]
    task_id: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SamplingParams:
    """Sampling configuration applied by an actor."""

    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 512
    seed: int | None = None
    stop: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Completion:
    """One model completion with the token trace required by RL."""

    text: str
    prompt_token_ids: tuple[int, ...] = ()
    response_token_ids: tuple[int, ...] = ()
    response_logprobs: tuple[float, ...] = ()
    finish_reason: str = "stop"
    usage: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.response_logprobs and len(self.response_logprobs) != len(self.response_token_ids):
            raise ValueError("response_logprobs must match response_token_ids")


@dataclass(frozen=True, slots=True)
class Action:
    """A structured action selected by a policy."""

    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    raw_text: str | None = None


@dataclass(frozen=True, slots=True)
class Artifact:
    """A file or opaque object produced during an episode."""

    name: str
    path: str | None = None
    mime_type: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Normalized result returned by a harness tool."""

    ok: bool
    content: str
    data: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None
    artifacts: tuple[Artifact, ...] = ()


@dataclass(frozen=True, slots=True)
class Observation:
    """Environment feedback after reset or a tool action."""

    content: str
    done: bool = False
    data: Mapping[str, Any] = field(default_factory=dict)
    artifacts: tuple[Artifact, ...] = ()


@dataclass(frozen=True, slots=True)
class StepResult:
    """A complete harness step result."""

    observation: Observation
    tool_result: ToolResult
    latency_ms: float = 0.0

    @property
    def done(self) -> bool:
        return self.observation.done


@dataclass(frozen=True, slots=True)
class Turn:
    """One actor-action-harness cycle."""

    index: int
    prompt: Prompt
    completion: Completion
    action: Action
    step: StepResult
    started_at: str
    finished_at: str


@dataclass(frozen=True, slots=True)
class RewardResult:
    """A scalar reward plus inspectable components."""

    total: float
    components: Mapping[str, float] = field(default_factory=dict)
    success: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)


class RewardRecording:
    """Mixin for records that track a scored ``RewardResult``."""

    __slots__ = ()

    total_reward: float
    reward_components: Mapping[str, float]
    success: bool
    metadata: Mapping[str, Any]

    def record_reward(self, reward: RewardResult) -> None:
        self.total_reward = reward.total
        self.reward_components = dict(reward.components)
        self.success = reward.success
        self.metadata = {**self.metadata, "reward": dict(reward.metadata)}


@dataclass(slots=True)
class Episode(RewardRecording):
    """A complete Agent trajectory for one task."""

    id: str
    task: Task
    group_id: str
    model_version: str
    harness_version: str
    seed: int | None
    started_at: str
    turns: list[Turn] = field(default_factory=list)
    terminal: bool = False
    success: bool = False
    exit_reason: str = "running"
    total_reward: float = 0.0
    reward_components: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    finished_at: str | None = None

    def finish(self, reason: str) -> None:
        self.exit_reason = reason
        self.terminal = True
        self.finished_at = utc_now()

    def to_dict(self) -> JsonDict:
        return to_jsonable(self)


def stable_text_tokens(text: str) -> tuple[int, ...]:
    """Create deterministic pseudo-token IDs for dependency-free demos and tests."""
    return tuple(text.encode("utf-8"))
