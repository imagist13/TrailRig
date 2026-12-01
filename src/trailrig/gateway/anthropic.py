"""Anthropic Messages frontend for harnesses such as Claude Code."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from trailrig.contracts import SamplingParams
from trailrig.gateway.contracts import ChatCompletionRequest, GatewayCompletion
from trailrig.gateway.protocols import (
    argument_object,
    request_suffix,
    sse_frame,
    text_of,
    visible_text,
)

PING = b'event: ping\ndata: {"type": "ping"}\n\n'

# Claude Code prefixes its system prompt with a per-request billing header.
# Keeping it would make every turn's prompt diverge at the first token and
# break prefix-continuous trajectory chaining.
_BILLING_HEADER = re.compile(r"^\s*x-anthropic-billing-header:[^\n]*\n?", re.IGNORECASE)

_DEFAULT_MAX_TOKENS = 512


def _blocks(content: object) -> list[Mapping[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [block for block in content if isinstance(block, Mapping)]
    return []


def _assistant_message(blocks: Sequence[Mapping[str, Any]]) -> dict[str, object]:
    text = "\n".join(
        str(block["text"]) for block in blocks if block.get("type") == "text" and block.get("text")
    )
    tool_calls = [
        {
            "id": str(block.get("id", "")),
            "type": "function",
            "function": {
                "name": str(block.get("name", "")),
                "arguments": _dump_arguments(block.get("input")),
            },
        }
        for block in blocks
        if block.get("type") == "tool_use"
    ]
    message: dict[str, object] = {"role": "assistant", "content": text or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def _dump_arguments(value: object) -> str:
    return json.dumps(value if isinstance(value, Mapping) else {}, ensure_ascii=False)


def _tool_result_text(block: Mapping[str, Any]) -> str:
    text = text_of(block.get("content") or "")
    return f"[Tool Error] {text}" if block.get("is_error") else text


def _user_messages(blocks: Sequence[Mapping[str, Any]]) -> list[dict[str, object]]:
    results = [block for block in blocks if block.get("type") == "tool_result"]
    texts = [
        str(block["text"]) for block in blocks if block.get("type") == "text" and block.get("text")
    ]
    if not results:
        return [{"role": "user", "content": "\n".join(texts)}]
    messages: list[dict[str, object]] = [
        {
            "role": "tool",
            "tool_call_id": str(block.get("tool_use_id", "")),
            "content": _tool_result_text(block),
        }
        for block in results
    ]
    if texts:
        messages.append({"role": "user", "content": "\n".join(texts)})
    return messages


def _tools(raw_tools: object) -> tuple[dict[str, object], ...]:
    if not isinstance(raw_tools, list):
        return ()
    tools: list[dict[str, object]] = []
    for tool in raw_tools:
        if not isinstance(tool, Mapping) or "input_schema" not in tool:
            continue
        schema = tool.get("input_schema")
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": str(tool.get("name", "")),
                    "description": str(tool.get("description", "")),
                    "parameters": (
                        dict(schema)
                        if isinstance(schema, Mapping)
                        else {"type": "object", "properties": {}}
                    ),
                },
            }
        )
    return tuple(tools)


def _stop_sequences(payload: Mapping[str, Any]) -> tuple[str, ...]:
    raw_stop = payload.get("stop_sequences", ())
    if not isinstance(raw_stop, list):
        return ()
    return tuple(str(item) for item in raw_stop if item)


def parse_request(
    payload: Mapping[str, Any],
    *,
    default_model: str = "trailrig-model",
) -> ChatCompletionRequest:
    """Convert an Anthropic Messages request into a chat completion request."""
    messages: list[dict[str, object]] = []
    system = payload.get("system")
    if system is not None:
        system_text = _BILLING_HEADER.sub("", text_of(system), count=1)
        if system_text:
            messages.append({"role": "system", "content": system_text})
    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("messages must be a non-empty list")
    for raw_message in raw_messages:
        if not isinstance(raw_message, Mapping):
            continue
        role = str(raw_message.get("role", "user"))
        blocks = _blocks(raw_message.get("content", ""))
        if role == "assistant":
            messages.append(_assistant_message(blocks))
        elif role == "user":
            messages.extend(_user_messages(blocks))
        else:
            messages.append({"role": role, "content": text_of(blocks)})
    max_tokens = payload.get("max_tokens", _DEFAULT_MAX_TOKENS)
    return ChatCompletionRequest(
        model=str(payload.get("model") or default_model),
        messages=tuple(messages),
        tools=_tools(payload.get("tools")),
        sampling=SamplingParams(
            temperature=float(payload.get("temperature", 0.0)),
            top_p=float(payload.get("top_p", 1.0)),
            max_tokens=max(1, int(max_tokens or _DEFAULT_MAX_TOKENS)),
            stop=_stop_sequences(payload),
        ),
        stream=bool(payload.get("stream", False)),
        raw=dict(payload),
    )


def _stop_reason(completion: GatewayCompletion) -> str:
    if completion.tool_calls:
        return "tool_use"
    reason = completion.completion.finish_reason
    if reason in ("length", "max_tokens"):
        return "max_tokens"
    if reason == "stop_sequence":
        return "stop_sequence"
    return "end_turn"


def _usage(completion: GatewayCompletion) -> dict[str, int]:
    return {
        "input_tokens": len(completion.completion.prompt_token_ids),
        "output_tokens": len(completion.completion.response_token_ids),
    }


def _content_blocks(completion: GatewayCompletion) -> list[dict[str, object]]:
    content: list[dict[str, object]] = []
    text = visible_text(completion)
    if text:
        content.append({"type": "text", "text": text})
    content.extend(
        {
            "type": "tool_use",
            "id": call.id,
            "name": call.name,
            "input": argument_object(call),
        }
        for call in completion.tool_calls
    )
    return content


def response_payload(
    request_id: str,
    request: ChatCompletionRequest,
    completion: GatewayCompletion,
) -> dict[str, object]:
    """Render a non-streaming Anthropic Messages response."""
    return {
        "id": f"msg_{request_suffix(request_id)}",
        "type": "message",
        "role": "assistant",
        "model": request.model,
        "content": _content_blocks(completion),
        "stop_reason": _stop_reason(completion),
        "stop_sequence": None,
        "usage": _usage(completion),
    }


def _block_events(
    index: int,
    block: dict[str, object],
    deltas: Sequence[dict[str, object]],
) -> list[tuple[str, dict[str, object]]]:
    return [
        (
            "content_block_start",
            {"type": "content_block_start", "index": index, "content_block": block},
        ),
        *(
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": index, "delta": delta},
            )
            for delta in deltas
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": index}),
    ]


def stream_events(
    request_id: str,
    request: ChatCompletionRequest,
    completion: GatewayCompletion,
) -> list[tuple[str, dict[str, object]]]:
    """Replay one complete sampling result as Anthropic SSE events."""
    message_id = f"msg_{request_suffix(request_id)}"
    usage = _usage(completion)
    events: list[tuple[str, dict[str, object]]] = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": request.model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": usage["input_tokens"], "output_tokens": 0},
                },
            },
        )
    ]
    text = visible_text(completion)
    index = 0
    if text:
        events += _block_events(
            index,
            {"type": "text", "text": ""},
            [{"type": "text_delta", "text": text}],
        )
        index += 1
    for call in completion.tool_calls:
        events += _block_events(
            index,
            {"type": "tool_use", "id": call.id, "name": call.name, "input": {}},
            [{"type": "input_json_delta", "partial_json": call.arguments}],
        )
        index += 1
    if not text and not completion.tool_calls:
        events += _block_events(index, {"type": "text", "text": ""}, [])
        index += 1
    events.append(
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": _stop_reason(completion), "stop_sequence": None},
                "usage": {"output_tokens": usage["output_tokens"]},
            },
        )
    )
    events.append(("message_stop", {"type": "message_stop"}))
    return events


def error_payload(status: int, message: str) -> dict[str, object]:
    """Render an error in the shape the Anthropic SDKs expect."""
    return {
        "type": "error",
        "error": {
            "type": "invalid_request_error" if status == 400 else "api_error",
            "message": message,
        },
    }


def stream_error_frame(message: str) -> bytes:
    """Encode an error that occurs after the SSE response has started."""
    return sse_frame("error", error_payload(500, message))
