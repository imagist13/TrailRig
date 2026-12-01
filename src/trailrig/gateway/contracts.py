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

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ChatCompletionRequest:
        sampling = payload.get("sampling", {})
        sampling_mapping = sampling if isinstance(sampling, Mapping) else {}
        return cls(
            model=str(payload["model"]),
            messages=tuple(
                dict(message)
                for message in payload.get("messages", [])
                if isinstance(message, Mapping)
            ),
            tools=tuple(
                dict(tool) for tool in payload.get("tools", []) if isinstance(tool, Mapping)
            ),
            sampling=SamplingParams(
                temperature=float(sampling_mapping.get("temperature", 0.0)),
                top_p=float(sampling_mapping.get("top_p", 1.0)),
                max_tokens=int(sampling_mapping.get("max_tokens", 512)),
                seed=sampling_mapping.get("seed"),
                stop=tuple(sampling_mapping.get("stop", ())),
            ),
            stream=bool(payload.get("stream", False)),
            raw=dict(payload.get("raw", {})),
        )


@dataclass(frozen=True, slots=True)
class OpenAIToolCall:
    """OpenAI-compatible tool call emitted by the model."""

    id: str
    name: str
    arguments: str

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> OpenAIToolCall:
        return cls(
            id=str(payload["id"]),
            name=str(payload["name"]),
            arguments=str(payload["arguments"]),
        )


@dataclass(frozen=True, slots=True)
class GatewayCompletion:
    """A model completion plus any structured tool calls."""

    completion: Completion
    tool_calls: tuple[OpenAIToolCall, ...] = ()

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> GatewayCompletion:
        completion_payload = payload["completion"]
        if not isinstance(completion_payload, Mapping):
            raise ValueError("completion must be an object")
        completion = Completion(
            text=str(completion_payload.get("text", "")),
            prompt_token_ids=tuple(completion_payload.get("prompt_token_ids", ())),
            response_token_ids=tuple(completion_payload.get("response_token_ids", ())),
            response_logprobs=tuple(completion_payload.get("response_logprobs", ())),
            finish_reason=str(completion_payload.get("finish_reason", "stop")),
            usage=dict(completion_payload.get("usage", {})),
        )
        return cls(
            completion=completion,
            tool_calls=tuple(
                OpenAIToolCall.from_dict(call)
                for call in payload.get("tool_calls", [])
                if isinstance(call, Mapping)
            ),
        )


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

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> GatewayExchange:
        request = payload["request"]
        response = payload["response"]
        if not isinstance(request, Mapping) or not isinstance(response, Mapping):
            raise ValueError("exchange request and response must be objects")
        return cls(
            id=str(payload["id"]),
            session_id=str(payload["session_id"]),
            task_id=str(payload["task_id"]),
            group_id=str(payload["group_id"]),
            index=int(payload["index"]),
            request=ChatCompletionRequest.from_dict(request),
            response=GatewayCompletion.from_dict(response),
            started_at=str(payload["started_at"]),
            finished_at=str(payload["finished_at"]),
            latency_ms=float(payload["latency_ms"]),
        )
