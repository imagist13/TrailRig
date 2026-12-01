"""Helpers shared by the gateway's non-chat protocol adapters."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from trailrig.gateway.contracts import GatewayCompletion, OpenAIToolCall

_TEXT_BLOCK_TYPES = frozenset({"text", "input_text", "output_text"})


def text_of(value: object) -> str:
    """Flatten a string or a content-block list into plain text."""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return ""
    parts: list[str] = []
    for block in value:
        if not isinstance(block, Mapping):
            continue
        if block.get("type") in _TEXT_BLOCK_TYPES and block.get("text"):
            parts.append(str(block["text"]))
    return "\n".join(parts)


def request_suffix(request_id: str) -> str:
    """Strip the OpenAI request prefix so protocol ids share one trace id."""
    return request_id.removeprefix("chatcmpl-")


def visible_text(completion: GatewayCompletion) -> str:
    """Text safe to expose to a harness.

    Raw backend text can contain the model's own ``<tool_call>`` markup, so
    tool-producing turns expose no text block, matching the chat endpoint.
    """
    return "" if completion.tool_calls else completion.completion.text


def argument_object(call: OpenAIToolCall) -> dict[str, Any]:
    """Parse OpenAI-style JSON arguments into the object an adapter returns."""
    try:
        parsed = json.loads(call.arguments)
    except (json.JSONDecodeError, TypeError):
        return {"raw": call.arguments}
    return parsed if isinstance(parsed, dict) else {"value": parsed}


def sse_frame(event: str, payload: Mapping[str, object]) -> bytes:
    """Encode one named server-sent event."""
    body = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {body}\n\n".encode()
