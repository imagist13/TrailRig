"""Requests and traces captured by the TrailRig model gateway."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from trailrig.contracts import Completion, SamplingParams


@dataclass(frozen=True, slots=True)
class ChatCompletionRequest:
    """Normalized subset of an OpenAI chat completion request."""

    model: str
    messages: tuple[Mapping[str, object], ...]
    tools: tuple[Mapping[str, object], ...] = ()
    sampling: SamplingParams = field(default_factory=SamplingParams)
    stream: bool = False
    raw: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class OpenAIToolCall:
    """OpenAI-compatible tool call emitted by the model."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class GatewayCompletion:
    """A model completion plus any structured tool calls."""

    completion: Completion
    tool_calls: tuple[OpenAIToolCall, ...] = ()


@dataclass(frozen=True, slots=True)
class GatewayExchange:
    """One model request made by an external harness."""

    id: str
    session_id: str
    task_id: str
    group_id: str
    index: int
    request: ChatCompletionRequest
    response: GatewayCompletion
    started_at: str
    finished_at: str
    latency_ms: float
