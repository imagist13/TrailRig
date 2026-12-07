import json
import time
import urllib.error
import urllib.request

import pytest

from trailrig.contracts import Completion, stable_text_tokens
from trailrig.gateway import anthropic, responses
from trailrig.gateway.contracts import ChatCompletionRequest, GatewayCompletion, OpenAIToolCall
from trailrig.gateway.server import ModelGateway


class _RecordingBackend:
    model_version = "recording-backend-v1"

    def __init__(
        self,
        *,
        text: str = "understood",
        tool_calls: tuple[OpenAIToolCall, ...] = (),
    ) -> None:
        self.text = text
        self.tool_calls = tool_calls
        self.requests: list[ChatCompletionRequest] = []

    def complete(
        self,
        request: ChatCompletionRequest,
        *,
        session_id: str = "default",
    ) -> GatewayCompletion:
        del session_id
        self.requests.append(request)
        response_tokens = stable_text_tokens(self.text or "tool_call")
        return GatewayCompletion(
            completion=Completion(
                text=self.text,
                prompt_token_ids=stable_text_tokens("prompt"),
                response_token_ids=response_tokens,
                response_logprobs=tuple(-0.01 for _ in response_tokens),
                finish_reason="stop",
                usage={},
            ),
            tool_calls=self.tool_calls,
        )


class _SlowBackend(_RecordingBackend):
    def complete(
        self,
        request: ChatCompletionRequest,
        *,
        session_id: str = "default",
    ) -> GatewayCompletion:
        time.sleep(0.1)
        return super().complete(request, session_id=session_id)


def _post(
    gateway: ModelGateway,
    path: str,
    payload: dict[str, object],
    *,
    headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    request = urllib.request.Request(
        gateway.root_url + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.status, response.read().decode("utf-8")


def _anthropic_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "model": "claude-test",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "Add 2"}],
    }
    payload.update(overrides)
    return payload


def _responses_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "model": "codex-test",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Add 2"}],
            }
        ],
    }
    payload.update(overrides)
    return payload


def _sse_events(raw: str) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    for frame in raw.split("\n\n"):
        if not frame.strip():
            continue
        lines = frame.splitlines()
        name = next(line.removeprefix("event: ") for line in lines if line.startswith("event: "))
        payload_line = next(line for line in lines if line.startswith("data: "))
        data = json.loads(payload_line.removeprefix("data: "))
        events.append((name, data))
    return events


def test_anthropic_request_becomes_chat_completion() -> None:
    request = anthropic.parse_request(
        {
            "model": "claude-test",
            "max_tokens": 128,
            "temperature": 0.2,
            "stop_sequences": ["</answer>"],
            "system": "x-anthropic-billing-header: cch=abc123\nYou are a coder.",
            "messages": [
                {"role": "user", "content": "Fix the bug."},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Let me look."},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "read_file",
                            "input": {"path": "a.py"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": "print(1)",
                        },
                        {"type": "text", "text": "<system-reminder>continue</system-reminder>"},
                    ],
                },
            ],
            "tools": [
                {
                    "name": "read_file",
                    "description": "Read a file.",
                    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
                }
            ],
        }
    )

    assert request.model == "claude-test"
    assert request.sampling.max_tokens == 128
    assert request.sampling.temperature == 0.2
    assert request.sampling.stop == ("</answer>",)
    assert request.messages[0] == {"role": "system", "content": "You are a coder."}
    assert request.messages[1] == {"role": "user", "content": "Fix the bug."}
    assistant = request.messages[2]
    assert assistant["role"] == "assistant"
    assert assistant["content"] == "Let me look."
    call = assistant["tool_calls"][0]  # type: ignore[index]
    assert call["id"] == "toolu_1"
    assert call["function"]["name"] == "read_file"
    assert json.loads(call["function"]["arguments"]) == {"path": "a.py"}
    assert request.messages[3] == {"role": "tool", "tool_call_id": "toolu_1", "content": "print(1)"}
    assert request.messages[4]["role"] == "user"
    assert request.tools[0]["function"]["parameters"]["type"] == "object"
    assert request.raw["system"].startswith("x-anthropic-billing-header")


def test_anthropic_endpoint_returns_tool_use_and_records_exchange() -> None:
    backend = _RecordingBackend(
        text="",
        tool_calls=(OpenAIToolCall("call_0", "read_file", '{"path": "a.py"}'),),
    )
    with ModelGateway(backend) as gateway:
        gateway.begin_session("session-anthropic", "task-1", "group-1")
        status, raw = _post(
            gateway,
            "/v1/messages",
            _anthropic_payload(),
            headers={"x-api-key": "session-anthropic"},
        )
    assert status == 200
    body = json.loads(raw)
    assert body["type"] == "message"
    assert body["id"].startswith("msg_")
    assert body["content"] == [
        {"type": "tool_use", "id": "call_0", "name": "read_file", "input": {"path": "a.py"}}
    ]
    assert body["stop_reason"] == "tool_use"
    assert body["usage"]["input_tokens"] > 0
    exchanges = gateway.exchanges("session-anthropic")
    assert len(exchanges) == 1
    assert exchanges[0].request.messages[-1] == {"role": "user", "content": "Add 2"}
    assert backend.requests[0].sampling.max_tokens == 64


def test_anthropic_stream_replays_text_as_events() -> None:
    with ModelGateway(_RecordingBackend(text="hello there")) as gateway:
        gateway.begin_session("session-stream", "task-1", "group-1")
        status, raw = _post(
            gateway,
            "/v1/messages",
            _anthropic_payload(stream=True),
            headers={
                "Authorization": "Bearer trailrig-local",
                "X-TrailRig-Session-ID": "session-stream",
            },
        )
    assert status == 200
    events = _sse_events(raw)
    assert [name for name, _ in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[2][1]["delta"] == {"type": "text_delta", "text": "hello there"}
    assert events[4][1]["delta"]["stop_reason"] == "end_turn"
    assert events[4][1]["usage"]["output_tokens"] > 0


def test_anthropic_stream_keeps_connection_alive(monkeypatch) -> None:
    monkeypatch.setattr("trailrig.gateway.server._STREAM_PING_SECONDS", 0.01)
    with ModelGateway(_SlowBackend(text="hi")) as gateway:
        gateway.begin_session("session-slow", "task-1", "group-1")
        status, raw = _post(
            gateway,
            "/v1/messages?beta=true",
            _anthropic_payload(stream=True),
            headers={"x-api-key": "session-slow"},
        )
    assert status == 200
    names = [name for name, _ in _sse_events(raw)]
    assert "ping" in names
    assert names.index("ping") < names.index("message_start")
    assert names[-1] == "message_stop"


def test_responses_request_becomes_chat_completion() -> None:
    request = responses.parse_request(
        {
            "model": "codex-test",
            "instructions": "You are Codex.",
            "max_output_tokens": 256,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Fix it."}],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Reading."}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "shell",
                    "arguments": '{"cmd": "ls"}',
                },
                {"type": "function_call_output", "call_id": "call_1", "output": "a.py"},
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "shell",
                    "description": "Run a command.",
                    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                }
            ],
        }
    )

    assert request.model == "codex-test"
    assert request.sampling.max_tokens == 256
    assert request.messages[0] == {"role": "system", "content": "You are Codex."}
    assert request.messages[1] == {"role": "user", "content": "Fix it."}
    assistant = request.messages[2]
    assert assistant["role"] == "assistant"
    assert assistant["content"] == "Reading."
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"cmd": "ls"}'
    assert request.messages[3] == {"role": "tool", "tool_call_id": "call_1", "content": "a.py"}
    assert request.tools[0]["function"]["name"] == "shell"


def test_responses_endpoint_returns_message_output() -> None:
    with ModelGateway(_RecordingBackend(text="done")) as gateway:
        gateway.begin_session("session-responses", "task-2", "group-2")
        status, raw = _post(
            gateway,
            "/v1/responses",
            _responses_payload(),
            headers={"x-api-key": "session-responses"},
        )
    assert status == 200
    body = json.loads(raw)
    assert body["object"] == "response"
    assert body["status"] == "completed"
    assert body["id"].startswith("resp_")
    assert body["output"] == [
        {
            "type": "message",
            "id": body["output"][0]["id"],
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "done", "annotations": []}],
        }
    ]
    assert body["usage"]["total_tokens"] > 0
    assert body["instructions"] is None
    exchanges = gateway.exchanges("session-responses")
    assert len(exchanges) == 1
    assert exchanges[0].request.model == "codex-test"


def test_responses_stream_replays_function_call() -> None:
    backend = _RecordingBackend(
        text="",
        tool_calls=(OpenAIToolCall("call_7", "shell", '{"cmd": "ls"}'),),
    )
    with ModelGateway(backend) as gateway:
        gateway.begin_session("session-tools", "task-2", "group-2")
        status, raw = _post(
            gateway,
            "/v1/responses",
            _responses_payload(stream=True),
            headers={
                "Authorization": "Bearer trailrig-local",
                "X-TrailRig-Session-ID": "session-tools",
            },
        )
    assert status == 200
    events = _sse_events(raw)
    assert [name for name, _ in events] == [
        "response.created",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ]
    delta = events[2][1]
    assert delta["delta"] == '{"cmd": "ls"}'
    completed = events[-1][1]["response"]
    assert completed["status"] == "completed"
    assert completed["output"][0]["type"] == "function_call"
    assert completed["output"][0]["call_id"] == "call_7"
    assert completed["output"][0]["arguments"] == '{"cmd": "ls"}'


def test_gateway_rejects_unknown_credentials() -> None:
    with ModelGateway(_RecordingBackend()) as gateway:
        with pytest.raises(urllib.error.HTTPError) as error:
            _post(
                gateway,
                "/v1/messages",
                _anthropic_payload(),
                headers={"x-api-key": "not-a-session"},
            )
        assert error.value.code == 401
        body = json.loads(error.value.read().decode("utf-8"))
    assert body["type"] == "error"


def test_anthropic_billing_header_does_not_break_chained_prompts() -> None:
    first = anthropic.parse_request(
        _anthropic_payload(system="x-anthropic-billing-header: cch=one\nYou are Claude Code.")
    )
    second = anthropic.parse_request(
        _anthropic_payload(system="x-anthropic-billing-header: cch=two\nYou are Claude Code.")
    )
    assert first.messages == second.messages
