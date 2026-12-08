"""Threaded multi-protocol HTTP gateway for external harnesses."""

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
from trailrig.gateway import anthropic, responses
from trailrig.gateway.backends import ChatModelBackend
from trailrig.gateway.contracts import (
    ChatCompletionRequest,
    GatewayCompletion,
    GatewayExchange,
    OpenAIToolCall,
)
from trailrig.gateway.protocols import sse_frame

_POST_ROUTES = frozenset({"/v1/chat/completions", "/v1/messages", "/v1/responses"})
_STREAM_PING_SECONDS = 15.0


class TurnLimitExceeded(ValueError):
    """A session made more model calls than its configured ``max_turns``."""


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

    def _discard_body(self) -> None:
        """Drain the request before rejecting it so Windows does not RST."""
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > 0:
            self.rfile.read(length)

    def _route(self) -> str:
        return self.path.split("?", 1)[0]

    def do_GET(self) -> None:
        route = self._route()
        if route in ("/health", "/v1/health"):
            self._write_json(200, {"status": "ok"})
            return
        if route == "/v1/models":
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
        route = self._route()
        if route not in _POST_ROUTES:
            self._write_json(404, {"error": {"message": "route not found"}})
            return
        session_id = self._session_id()
        if session_id is None:
            self._discard_body()
            self._write_error(401, "invalid gateway token")
            return
        try:
            self.server.gateway.reserve_turn(session_id)
        except TurnLimitExceeded as exc:
            self._discard_body()
            self._write_error(400, str(exc))
            return
        try:
            payload = self._read_json()
            if route == "/v1/messages":
                self._handle_anthropic(payload, session_id)
            elif route == "/v1/responses":
                self._handle_responses(payload, session_id)
            else:
                self._handle_chat(payload, session_id)
        except ValueError as exc:
            self._write_error(400, str(exc))
        except Exception as exc:
            traceback.print_exc()
            self._write_error(500, f"{type(exc).__name__}: {exc}")

    def _session_id(self) -> str | None:
        """Resolve the trace session from the gateway token or a live session id.

        Harnesses that cannot set custom headers (Claude Code) use the session
        id itself as their API key, so a begun session id is also accepted.
        """
        credential = self.headers.get("x-api-key") or ""
        if not credential:
            authorization = self.headers.get("Authorization", "")
            if authorization.startswith("Bearer "):
                credential = authorization[len("Bearer ") :]
        if not credential:
            return None
        if credential == self.server.gateway.access_token:
            return self.headers.get("X-TrailRig-Session-ID") or "default"
        return self.server.gateway.session_id_for_token(credential)

    def _complete(
        self,
        request: ChatCompletionRequest,
        session_id: str,
    ) -> tuple[GatewayCompletion, str]:
        started_at = utc_now()
        started = time.perf_counter()
        response = self.server.gateway.backend.complete(request, session_id=session_id)
        latency_ms = (time.perf_counter() - started) * 1000
        request_id, _ = self.server.gateway.record_exchange(
            request,
            response,
            started_at,
            latency_ms,
            session_id=session_id,
        )
        return response, request_id

    def _handle_chat(self, payload: Mapping[str, Any], session_id: str) -> None:
        request = _normalize_request(payload)
        response, request_id = self._complete(request, session_id)
        if request.stream:
            self._write_stream(request_id, request.model, response)
        else:
            self._write_json(200, _chat_response(request_id, request.model, response))

    def _handle_anthropic(self, payload: Mapping[str, Any], session_id: str) -> None:
        request = anthropic.parse_request(
            payload,
            default_model=self.server.gateway.backend.model_version,
        )
        if request.stream:
            self._write_protocol_stream(request, session_id, anthropic)
        else:
            response, request_id = self._complete(request, session_id)
            self._write_json(200, anthropic.response_payload(request_id, request, response))

    def _handle_responses(self, payload: Mapping[str, Any], session_id: str) -> None:
        request = responses.parse_request(
            payload,
            default_model=self.server.gateway.backend.model_version,
        )
        if request.stream:
            self._write_protocol_stream(request, session_id, responses)
        else:
            response, request_id = self._complete(request, session_id)
            self._write_json(200, responses.response_payload(request_id, request, response))

    def _write_error(self, status: int, message: str) -> None:
        route = self._route()
        if route == "/v1/messages":
            payload = anthropic.error_payload(status, message)
        elif route == "/v1/responses":
            payload = responses.error_payload(status, message)
        else:
            payload = {"error": {"message": message}}
        self._write_json(status, payload)

    def _write_protocol_stream(
        self,
        request: ChatCompletionRequest,
        session_id: str,
        adapter: Any,
    ) -> None:
        """Stream a protocol response, keeping the connection alive while sampling."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        stop = threading.Event()
        lock = threading.Lock()

        def keep_alive() -> None:
            while not stop.wait(_STREAM_PING_SECONDS):
                with lock:
                    if stop.is_set():
                        return
                    try:
                        self.wfile.write(adapter.PING)
                    except OSError:
                        return

        pinger = threading.Thread(target=keep_alive, daemon=True)
        pinger.start()
        try:
            response, request_id = self._complete(request, session_id)
            events = tuple(adapter.stream_events(request_id, request, response))
            for index, (event, payload) in enumerate(events):
                if index == len(events) - 1:
                    stop.set()
                with lock:
                    self.wfile.write(sse_frame(event, payload))
        except Exception as exc:
            traceback.print_exc()
            with lock:
                try:
                    self.wfile.write(adapter.stream_error_frame(f"{type(exc).__name__}: {exc}"))
                except OSError:
                    pass
        finally:
            stop.set()
            pinger.join(timeout=1)

    def _write_stream(
        self,
        request_id: str,
        model: str,
        completion: GatewayCompletion,
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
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
    """Serve Chat Completions, Anthropic Messages and Responses endpoints."""

    def __init__(
        self,
        backend: ChatModelBackend,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        access_token: str = "trailrig-local",
        max_turns: int | None = None,
    ) -> None:
        if max_turns is not None and max_turns < 1:
            raise ValueError("max_turns must be positive")
        self.backend = backend
        self.host = host
        self.port = port
        self.access_token = access_token
        self.max_turns = max_turns
        self._server: _GatewayHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._exchanges: dict[str, list[GatewayExchange]] = defaultdict(list)
        self._sessions: dict[str, tuple[str, str]] = {}
        self._turns: dict[str, int] = {}
        self._limited: set[str] = set()

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("gateway is not running")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    @property
    def root_url(self) -> str:
        """Origin without ``/v1``, as Anthropic clients expect."""
        return self.base_url.removesuffix("/v1")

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
            self._turns[session_id] = 0
            self._limited.discard(session_id)
        self._notify_backend("begin_session", session_id)

    def end_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            self._turns.pop(session_id, None)
            self._limited.discard(session_id)
        self._notify_backend("end_session", session_id)

    def _notify_backend(self, method: str, session_id: str) -> None:
        """Let backends keep per-session state (e.g. a prefix memo chain)."""
        hook = getattr(self.backend, method, None)
        if callable(hook):
            hook(session_id)

    def reserve_turn(self, session_id: str) -> None:
        """Count one model call, raising once the session limit is reached.

        A request counts as a turn as soon as it is authenticated, even when
        the backend later fails; the limit bounds harness loops, not samples.
        """
        with self._lock:
            if self.max_turns is None:
                return
            used = self._turns.get(session_id, 0)
            if used >= self.max_turns:
                self._limited.add(session_id)
                raise TurnLimitExceeded(
                    f"session {session_id!r} reached max_turns={self.max_turns}"
                )
            self._turns[session_id] = used + 1

    def session_limited(self, session_id: str) -> bool:
        """Whether the session hit its turn limit before it ended."""
        with self._lock:
            return session_id in self._limited

    def session_id_for_token(self, token: str) -> str | None:
        """Return the session id when a harness authenticates with it."""
        with self._lock:
            return token if token in self._sessions else None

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
