"""OpenAI Responses frontend for harnesses such as Codex."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from trailrig.contracts import SamplingParams
from trailrig.gateway.contracts import ChatCompletionRequest, GatewayCompletion, OpenAIToolCall
from trailrig.gateway.protocols import (
    request_suffix,
    sse_frame,
    text_of,
    visible_text,
)

PING = b": ping\n\n"

_DEFAULT_MAX_OUTPUT_TOKENS = 512


def _message_item(item: Mapping[str, Any]) -> dict[str, object] | None:
    role = str(item.get("role", "user"))
    if role in ("developer", "system"):
        role = "system"
    text = text_of(item.get("content"))
    if role == "assistant" and not text:
        return None
    return {"role": role, "content": text}


def _function_call_item(item: Mapping[str, Any]) -> dict[str, object]:
    arguments = item.get("arguments")
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": str(item.get("call_id") or item.get("id", "")),
                "type": "function",
                "function": {
                    "name": str(item.get("name", "")),
                    "arguments": arguments if isinstance(arguments, str) else "{}",
                },
            }
        ],
    }


def _merge_assistant_turns(
    messages: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    """Collapse one model turn that Responses split across several items."""
    merged: list[dict[str, object]] = []
    for message in messages:
        previous = merged[-1] if merged else None
        mergeable = (
            previous is not None
            and previous.get("role") == "assistant"
            and message["role"] == "assistant"
        )
        if not mergeable:
            merged.append(dict(message))
            continue
        texts = [str(previous["content"])] if previous.get("content") else []
        if message.get("content"):
            texts.append(str(message["content"]))
        previous["content"] = "\n".join(texts) or None
        calls = [*previous.get("tool_calls", []), *message.get("tool_calls", [])]
        if calls:
            previous["tool_calls"] = calls
    return merged


def _tools(raw_tools: object) -> tuple[dict[str, object], ...]:
    if not isinstance(raw_tools, list):
        return ()
    tools: list[dict[str, object]] = []
    for tool in raw_tools:
        if not isinstance(tool, Mapping) or tool.get("type") != "function":
            continue
        parameters = tool.get("parameters")
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": str(tool.get("name", "")),
                    "description": str(tool.get("description", "")),
                    "parameters": (
                        dict(parameters)
                        if isinstance(parameters, Mapping)
                        else {"type": "object", "properties": {}}
                    ),
                },
            }
        )
    return tuple(tools)


def parse_request(
    payload: Mapping[str, Any],
    *,
    default_model: str = "trailrig-model",
) -> ChatCompletionRequest:
    """Convert an OpenAI Responses request into a chat completion request."""
    messages: list[dict[str, object]] = []
    instructions = payload.get("instructions")
    if isinstance(instructions, str) and instructions:
        messages.append({"role": "system", "content": instructions})
    raw_input = payload.get("input")
    if isinstance(raw_input, str):
        items: list[Mapping[str, Any]] = [{"type": "message", "role": "user", "content": raw_input}]
    elif isinstance(raw_input, list):
        items = [item for item in raw_input if isinstance(item, Mapping)]
    else:
        raise ValueError("input must be a string or a list of items")
    if not items:
        raise ValueError("input must not be empty")
    for item in items:
        kind = item.get("type")
        if kind == "message":
            message = _message_item(item)
            if message is not None:
                messages.append(message)
        elif kind == "function_call":
            messages.append(_function_call_item(item))
        elif kind == "function_call_output":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(item.get("call_id", "")),
                    "content": text_of(item.get("output")),
                }
            )
        # Reasoning and hosted-tool items have no chat-template equivalent.
    max_output_tokens = payload.get("max_output_tokens", _DEFAULT_MAX_OUTPUT_TOKENS)
    return ChatCompletionRequest(
        model=str(payload.get("model") or default_model),
        messages=tuple(_merge_assistant_turns(messages)),
        tools=_tools(payload.get("tools")),
        sampling=SamplingParams(
            temperature=float(payload.get("temperature", 0.0)),
            top_p=float(payload.get("top_p", 1.0)),
            max_tokens=max(1, int(max_output_tokens or _DEFAULT_MAX_OUTPUT_TOKENS)),
        ),
        stream=bool(payload.get("stream", False)),
        raw=dict(payload),
    )


def _usage(completion: GatewayCompletion) -> dict[str, object]:
    input_tokens = len(completion.completion.prompt_token_ids)
    output_tokens = len(completion.completion.response_token_ids)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    }


def _output_items(request_id: str, completion: GatewayCompletion) -> list[dict[str, object]]:
    suffix = request_suffix(request_id)
    output: list[dict[str, object]] = []
    text = visible_text(completion)
    if text:
        output.append(
            {
                "type": "message",
                "id": f"msg_{suffix}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        )
    output.extend(
        {
            "type": "function_call",
            "id": f"fc_{suffix}_{index}",
            "call_id": call.id,
            "name": call.name,
            "arguments": call.arguments,
            "status": "completed",
        }
        for index, call in enumerate(completion.tool_calls)
    )
    return output


def _response_object(
    request_id: str,
    request: ChatCompletionRequest,
    completion: GatewayCompletion,
    output: Sequence[dict[str, object]],
    *,
    final: bool,
) -> dict[str, object]:
    raw_tools = request.raw.get("tools")
    return {
        "id": f"resp_{request_suffix(request_id)}",
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed" if final else "in_progress",
        "error": None,
        "incomplete_details": None,
        "instructions": request.raw.get("instructions"),
        "model": request.model,
        "output": list(output),
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": list(raw_tools) if isinstance(raw_tools, list) else [],
        "usage": _usage(completion) if final else None,
    }


def response_payload(
    request_id: str,
    request: ChatCompletionRequest,
    completion: GatewayCompletion,
) -> dict[str, object]:
    """Render a non-streaming Responses API response."""
    output = _output_items(request_id, completion)
    return _response_object(request_id, request, completion, output, final=True)


def _event(event_type: str, **fields: object) -> tuple[str, dict[str, object]]:
    return event_type, {"type": event_type, **fields}


def _text_events(
    request_id: str,
    text: str,
    output_index: int,
) -> list[tuple[str, dict[str, object]]]:
    suffix = request_suffix(request_id)
    item_id = f"msg_{suffix}"
    started = {
        "type": "message",
        "id": item_id,
        "role": "assistant",
        "status": "in_progress",
        "content": [],
    }
    part = {"type": "output_text", "text": text, "annotations": []}
    completed = {
        "type": "message",
        "id": item_id,
        "role": "assistant",
        "status": "completed",
        "content": [part],
    }
    return [
        _event("response.output_item.added", output_index=output_index, item=started),
        _event(
            "response.content_part.added",
            output_index=output_index,
            content_index=0,
            item_id=item_id,
            part={"type": "output_text", "text": "", "annotations": []},
        ),
        _event(
            "response.output_text.delta",
            output_index=output_index,
            content_index=0,
            item_id=item_id,
            delta=text,
        ),
        _event(
            "response.output_text.done",
            output_index=output_index,
            content_index=0,
            item_id=item_id,
            text=text,
        ),
        _event(
            "response.content_part.done",
            output_index=output_index,
            content_index=0,
            item_id=item_id,
            part=part,
        ),
        _event("response.output_item.done", output_index=output_index, item=completed),
    ]


def _call_events(
    request_id: str,
    call_index: int,
    output_index: int,
    call: OpenAIToolCall,
) -> list[tuple[str, dict[str, object]]]:
    item_id = f"fc_{request_suffix(request_id)}_{call_index}"
    started = {
        "type": "function_call",
        "id": item_id,
        "call_id": call.id,
        "name": call.name,
        "arguments": "",
        "status": "in_progress",
    }
    completed = {**started, "arguments": call.arguments, "status": "completed"}
    return [
        _event("response.output_item.added", output_index=output_index, item=started),
        _event(
            "response.function_call_arguments.delta",
            output_index=output_index,
            item_id=item_id,
            delta=call.arguments,
        ),
        _event(
            "response.function_call_arguments.done",
            output_index=output_index,
            item_id=item_id,
            arguments=call.arguments,
        ),
        _event("response.output_item.done", output_index=output_index, item=completed),
    ]


def stream_events(
    request_id: str,
    request: ChatCompletionRequest,
    completion: GatewayCompletion,
) -> list[tuple[str, dict[str, object]]]:
    """Replay one complete sampling result as Responses SSE events."""
    events: list[tuple[str, dict[str, object]]] = [
        _event(
            "response.created",
            response=_response_object(request_id, request, completion, [], final=False),
        )
    ]
    output = _output_items(request_id, completion)
    text = visible_text(completion)
    output_index = 0
    if text:
        events += _text_events(request_id, text, output_index)
        output_index += 1
    for call_index, call in enumerate(completion.tool_calls):
        events += _call_events(request_id, call_index, output_index, call)
        output_index += 1
    events.append(
        _event(
            "response.completed",
            response=_response_object(request_id, request, completion, output, final=True),
        )
    )
    return events


def error_payload(status: int, message: str) -> dict[str, object]:
    """Render an error in the shape OpenAI clients expect."""
    return {
        "error": {
            "message": message,
            "type": "invalid_request_error" if status == 400 else "server_error",
            "param": None,
            "code": None,
        }
    }


def stream_error_frame(message: str) -> bytes:
    """Encode an error that occurs after the SSE response has started."""
    return sse_frame(
        "error",
        {"type": "error", "code": "server_error", "message": message, "param": None},
    )
