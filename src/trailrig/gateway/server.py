"""Threaded OpenAI-compatible HTTP gateway."""

from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from trailrig.contracts import SamplingParams, utc_now
from trailrig.gateway.backends import ChatModelBackend
from trailrig.gateway.contracts import (
    ChatCompletionRequest,
    GatewayCompletion,
    GatewayExchange,
    OpenAIToolCall,
)


def _sampling_params(payload: Mapping[str, Any]) -> SamplingParams:
    max_tokens = payload.get("max_tokens", payload.get("max_completion_tokens", 512))
    stop = payload.get("stop", ())
    if isinstance(stop, str):
        stop = (stop,)
    elif not isinstance(stop, list):
        stop = ()
    return SamplingParams(
        temperature=float(payload.get("temperature", 0.0)),
        top_p=float(payload.get("top_p", 1.0)),
        max_tokens=max(1, int(max_tokens or 512)),
        seed=payload.get("seed"),
        stop=tuple(str(item) for item in stop),
    )


def _normalize_request(payload: Mapping[str, Any]) -> ChatCompletionRequest:
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    tools = payload.get("tools", [])
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")
    return ChatCompletionRequest(
        model=str(payload.get("model", "trailrig-model")),
        messages=tuple(dict(message) for message in messages if isinstance(message, Mapping)),
        tools=tuple(dict(tool) for tool in tools if isinstance(tool, Mapping)),
        sampling=_sampling_params(payload),
        stream=bool(payload.get("stream", False)),
        raw=dict(payload),
    )


def _tool_calls_payload(tool_calls: Sequence[OpenAIToolCall]) -> list[dict[str, object]]:
    return [
        {
            "id": call.id,
            "type": "function",
            "function": {"name": call.name, "arguments": call.arguments},
        }
        for call in tool_calls
    ]


def _chat_response(
    request_id: str,
    model: str,
    completion: GatewayCompletion,
) -> dict[str, object]:
    tool_calls = _tool_calls_payload(completion.tool_calls)
    message: dict[str, object] = {
        "role": "assistant",
        "content": None if tool_calls else completion.completion.text,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": (
                    "tool_calls" if tool_calls else completion.completion.finish_reason
                ),
            }
        ],
        "usage": {
            "prompt_tokens": len(completion.completion.prompt_token_ids),
            "completion_tokens": len(completion.completion.response_token_ids),
            "total_tokens": (
                len(completion.completion.prompt_token_ids)
                + len(completion.completion.response_token_ids)
            ),
        },
    }


class _GatewayHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    gateway: ModelGateway


class _GatewayHandler(BaseHTTPRequestHandler):
    server: _GatewayHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def _write_json(self, status: int, payload: Mapping[str, object]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        return payload

    def do_GET(self) -> None:
        if self.path in ("/health", "/v1/health"):
            self._write_json(200, {"status": "ok"})
            return
        if self.path == "/v1/models":
            model = self.server.gateway.backend.model_version
            self._write_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": model, "object": "model", "owned_by": "trailrig"}],
                },
            )
            return
        self._write_json(404, {"error": {"message": "route not found"}})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._write_json(404, {"error": {"message": "route not found"}})
            return
        authorization = self.headers.get("Authorization", "")
        if authorization != f"Bearer {self.server.gateway.access_token}":
            self._write_json(401, {"error": {"message": "invalid gateway token"}})
            return
        try:
            request = _normalize_request(self._read_json())
            started_at = utc_now()
            started = time.perf_counter()
            response = self.server.gateway.backend.complete(request)
            latency_ms = (time.perf_counter() - started) * 1000
            request_id, exchange = self.server.gateway.record_exchange(
                request,
                response,
                started_at,
                latency_ms,
                session_id=self.headers.get(
                    "X-TrailRig-Session-ID",
                    "default",
                ),
            )
            body = _chat_response(request_id, request.model, response)
            if request.stream:
                self._write_stream(request_id, request.model, response)
            else:
                self._write_json(200, body)
        except ValueError as exc:
            self._write_json(400, {"error": {"message": str(exc)}})
        except Exception as exc:
            traceback.print_exc()
            self._write_json(
                500,
                {
                    "error": {
                        "message": f"{type(exc).__name__}: {exc}",
                    }
                },
            )

    def _write_stream(
        self,
        request_id: str,
        model: str,
        completion: GatewayCompletion,
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        delta: dict[str, object] = {
            "role": "assistant",
            "content": None if completion.tool_calls else completion.completion.text,
        }
        if completion.tool_calls:
            delta["tool_calls"] = _tool_calls_payload(completion.tool_calls)
        first = {
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        final = {
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": (
                        "tool_calls"
                        if completion.tool_calls
                        else completion.completion.finish_reason
                    ),
                }
            ],
        }
        self.wfile.write(f"data: {json.dumps(first, ensure_ascii=False)}\n\n".encode())
        self.wfile.write(f"data: {json.dumps(final, ensure_ascii=False)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


class ModelGateway:
    """Serve an OpenAI-compatible endpoint and record every exchange."""

    def __init__(
        self,
        backend: ChatModelBackend,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        access_token: str = "trailrig-local",
    ) -> None:
        self.backend = backend
        self.host = host
        self.port = port
        self.access_token = access_token
        self._server: _GatewayHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._exchanges: dict[str, list[GatewayExchange]] = defaultdict(list)
        self._sessions: dict[str, tuple[str, str]] = {}

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("gateway is not running")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> ModelGateway:
        if self._server is not None:
            return self
        server = _GatewayHTTPServer((self.host, self.port), _GatewayHandler)
        server.gateway = self
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._server = None
        self._thread = None

    def begin_session(self, session_id: str, task_id: str, group_id: str) -> None:
        with self._lock:
            self._sessions[session_id] = (task_id, group_id)
            self._exchanges[session_id] = []

    def end_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def exchanges(self, session_id: str) -> tuple[GatewayExchange, ...]:
        with self._lock:
            return tuple(self._exchanges.get(session_id, ()))

    def record_exchange(
        self,
        request: ChatCompletionRequest,
        response: GatewayCompletion,
        started_at: str,
        latency_ms: float,
        session_id: str = "default",
    ) -> tuple[str, GatewayExchange]:
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        with self._lock:
            task_id, group_id = self._sessions.get(session_id, ("unknown", "unknown"))
            if session_id not in self._exchanges:
                self._exchanges[session_id] = []
            exchange = GatewayExchange(
                id=request_id,
                session_id=session_id,
                task_id=task_id,
                group_id=group_id,
                index=len(self._exchanges[session_id]),
                request=request,
                response=response,
                started_at=started_at,
                finished_at=utc_now(),
                latency_ms=latency_ms,
            )
            self._exchanges[session_id].append(exchange)
        return request_id, exchange

    def __enter__(self) -> ModelGateway:
        return self.start()

    def __exit__(self, *args: object) -> None:
        del args
        self.stop()
