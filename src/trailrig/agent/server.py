"""HTTP sidecar that pairs the model gateway with Go sandbox workers.

The worker calls three control routes, authenticated with a bearer admin
token:

``POST /v1/sessions``
    Open a harness session, register it with the model gateway, and return an
    opaque ``LaunchPlan`` plus the session and run ids.

``POST /v1/sessions/{id}/finish``
    Close the session, read the captured exchanges, build and score a
    ``HarnessRun``, and write ``<run id>.json`` for the orchestrator.

``POST /v1/sessions/{id}/abort``
    Same record-keeping path when the worker could not complete the run.

``POST /v1/admin/sampler``
    Hot-swap the gateway backend to new sampler weights between experiments.
    ``{"model_path": "trio://..."}`` continues from a checkpoint and
    ``{"model_path": null}`` returns to the base model.

The sidecar never starts, supervises or inspects a sandbox; it only describes
what should run and grades the result it is handed.
"""

from __future__ import annotations

import hmac
import json
import os
import threading
import traceback
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from trailrig.agent.plans import build_launch_plan
from trailrig.contracts import RewardResult, Task, to_jsonable
from trailrig.external.config import ExternalConfig
from trailrig.external.contracts import HarnessRun
from trailrig.external.factories import create_backend, create_reward
from trailrig.gateway.backends import ChatModelBackend
from trailrig.gateway.server import ModelGateway

_MAX_BODY_BYTES = 32 << 20


class SessionNotFound(LookupError):
    """The session id is unknown, already finished, or already aborted."""


class _RouteNotFound(LookupError):
    """The request path does not match a sidecar control route."""


class _BodyTooLarge(ValueError):
    """The request body exceeds the sidecar limit."""


@dataclass(slots=True)
class _Session:
    task: Task
    run: HarnessRun
    group_id: str
    sample_index: int


class AgentSidecar:
    """Own one model gateway and the session records for a static shard."""

    def __init__(
        self,
        config: ExternalConfig,
        *,
        backend: ChatModelBackend | None = None,
        reward: Any | None = None,
        backend_factory: Callable[[ExternalConfig], ChatModelBackend] | None = None,
        results_dir: Path | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        gateway_port: int = 0,
        gateway_token: str = "trailrig-local",
        admin_token: str = "",
    ) -> None:
        self.config = config
        if backend is None:
            backend, _ = create_backend(config, training=False)
        self.backend = backend
        self._backend_factory = backend_factory
        self.sampler_model_path = _sampler_model_path(config)
        self.reward = reward if reward is not None else create_reward(config)
        self.results_dir = Path(
            results_dir if results_dir is not None else config.output_dir / "agent"
        ).resolve()
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.host = host
        self.port = port
        self.admin_token = admin_token
        self.gateway = ModelGateway(
            backend,
            host=host,
            port=gateway_port,
            access_token=gateway_token,
            max_turns=config.harness.max_turns,
        )
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()
        self._server: _AgentHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def agent_url(self) -> str:
        if self._server is None:
            raise RuntimeError("agent sidecar is not running")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def gateway_url(self) -> str:
        return self.gateway.root_url

    @property
    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def start(self) -> AgentSidecar:
        if self._server is not None:
            return self
        self.gateway.start()
        server = _AgentHTTPServer((self.host, self.port), _AgentHandler)
        server.sidecar = self
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        server, thread = self._server, self._thread
        self._server = None
        self._thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=5)
        self.gateway.stop()

    def begin(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate a begin request and return its session identity and plan."""
        episode_id = _required_text(payload, "episode_id")
        experiment_id = _required_text(payload, "experiment_id")
        task_id = _required_text(payload, "task_id")
        workspace = Path(_required_text(payload, "workspace"))
        if not workspace.is_absolute():
            raise ValueError("workspace must be an absolute host path")
        task = _task_from_payload(payload.get("task"))
        if task.id != task_id:
            raise ValueError(f"task id {task.id!r} does not match request {task_id!r}")
        group_id = str(payload.get("group_id") or task.id)
        sample_index = payload.get("sample_index", 0)
        if isinstance(sample_index, bool) or not isinstance(sample_index, int):
            raise ValueError("sample_index must be an integer")

        workspace.mkdir(parents=True, exist_ok=True)
        session_id = uuid.uuid4().hex
        session_dir = workspace.parent
        run = HarnessRun.create(
            task=task,
            group_id=group_id,
            sample_index=sample_index,
            harness_name=self.config.harness.name,
            model_version=self.config.model,
            workspace=str(workspace),
            stdout_path=str(session_dir / "stdout.log"),
            stderr_path=str(session_dir / "stderr.log"),
        )
        run.metadata = {
            "episode_id": episode_id,
            "experiment_id": experiment_id,
            "session_id": session_id,
        }
        plan = build_launch_plan(
            self.config,
            task=task,
            session_id=session_id,
            run_id=run.id,
            gateway=self.gateway,
            workspace=workspace,
        )
        with self._lock:
            self._sessions[session_id] = _Session(
                task=task,
                run=run,
                group_id=group_id,
                sample_index=sample_index,
            )
        self.gateway.begin_session(session_id, task.id, group_id)
        return {"session_id": session_id, "run_id": run.id, "plan": plan}

    def finish(self, session_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Record a completed sandbox run, score it, and persist the run JSON."""
        exit_code = _optional_exit_code(payload)
        timed_out = payload.get("timed_out", False)
        if not isinstance(timed_out, bool):
            raise ValueError("timed_out must be a boolean")
        raw_error = payload.get("error")
        if raw_error is not None and not isinstance(raw_error, str):
            raise ValueError("error must be a string")
        result = payload.get("result") or {}
        if not isinstance(result, Mapping):
            raise ValueError("result must be a JSON object")
        stdout = payload.get("stdout") or ""
        stderr = payload.get("stderr") or ""
        if not isinstance(stdout, str) or not isinstance(stderr, str):
            raise ValueError("stdout and stderr must be strings")

        session = self._take(session_id)
        exchanges, limited = self._close_gateway_session(session_id)
        error = raw_error or None
        if timed_out:
            error = error or "timeout"
        elif exit_code is not None and exit_code != 0:
            error = error or f"harness_exit_{exit_code}"
        elif exit_code == 0 and not result and self.config.harness.result_file:
            error = error or "missing_harness_result"

        run = session.run
        if limited:
            run.metadata = {**run.metadata, "limited": True}
        run.finish(
            exit_code=exit_code,
            timed_out=timed_out,
            exchanges=exchanges,
            error=error,
            result=result,
        )
        self._write_logs(run, stdout, stderr)
        response = self._score_and_store(session)
        response["limited"] = limited
        return response

    def abort(self, session_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Record a session the worker could not finish as an infrastructure run."""
        reason = payload.get("error")
        if reason is not None and not isinstance(reason, str):
            raise ValueError("error must be a string")
        session = self._take(session_id)
        exchanges, limited = self._close_gateway_session(session_id)
        if limited:
            session.run.metadata = {**session.run.metadata, "limited": True}
        session.run.finish(
            exit_code=None,
            timed_out=False,
            exchanges=exchanges,
            error=reason or "aborted",
        )
        # Keep any logs the worker captured before the abort; only the finish
        # path carries replacement stdout/stderr.
        response = self._score_and_store(session)
        response["limited"] = limited
        return response

    def set_sampler(self, model_path: str | None) -> dict[str, Any]:
        """Point the gateway at new sampler weights.

        Swapping between experiments keeps per-session prefix memos from being
        shared across model versions; do not call this while sessions are live.
        """
        if model_path is not None and (not isinstance(model_path, str) or not model_path.strip()):
            raise ValueError("model_path must be a non-empty string or null")
        backend_config = dict(self.config.backend)
        if model_path is None:
            backend_config.pop("model_path", None)
        else:
            backend_config["model_path"] = model_path
        config = replace(self.config, backend=backend_config)
        if self._backend_factory is not None:
            backend = self._backend_factory(config)
        else:
            backend, _ = create_backend(config, training=False)
        with self._lock:
            self.config = config
            self.backend = backend
            self.sampler_model_path = model_path
        self.gateway.backend = backend
        return {"model_path": model_path, "model": backend.model_version}

    def _take(self, session_id: str) -> _Session:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            raise SessionNotFound(session_id)
        return session

    def _close_gateway_session(self, session_id: str) -> tuple[tuple[Any, ...], bool]:
        limited = self.gateway.session_limited(session_id)
        exchanges = self.gateway.exchanges(session_id)
        self.gateway.end_session(session_id)
        return exchanges, limited

    def _score_and_store(self, session: _Session) -> dict[str, Any]:
        run = session.run
        try:
            reward = self.reward.score(session.task, run)
        except Exception as exc:
            traceback.print_exc()
            run.error = f"reward_failure: {type(exc).__name__}: {exc}"
            reward = RewardResult(
                total=-1.0,
                components={"infrastructure": -1.0},
                success=False,
                metadata={"error": str(exc)},
            )
        run.record_reward(reward)
        run_path = self._write_run(run)
        return {
            "run_path": str(run_path),
            "reward": float(run.total_reward),
            "eligible": bool(run.eligible_for_training),
            "success": bool(run.success),
            "error": run.error or "",
        }

    def _write_run(self, run: HarnessRun) -> Path:
        path = self.results_dir / f"{run.id}.json"
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            json.dumps(to_jsonable(run.to_dict()), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
        return path

    def _write_logs(self, run: HarnessRun, stdout: str, stderr: str) -> None:
        for target, content in ((run.stdout_path, stdout), (run.stderr_path, stderr)):
            try:
                path = Path(target)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            except OSError:
                traceback.print_exc()


class _AgentHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    sidecar: AgentSidecar


class _AgentHandler(BaseHTTPRequestHandler):
    server: _AgentHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def _write_json(self, status: int, payload: Mapping[str, object]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass

    def _route(self) -> str:
        return self.path.split("?", 1)[0]

    def _authorized(self) -> bool:
        expected = self.server.sidecar.admin_token
        if not expected:
            return True
        provided = self.headers.get("Authorization", "")
        return hmac.compare_digest(
            provided.encode("utf-8"),
            f"Bearer {expected}".encode(),
        )

    def _read_json(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length", "0") or "0"
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length < 0:
            raise ValueError("invalid Content-Length")
        if length > _MAX_BODY_BYTES:
            self.close_connection = True
            raise _BodyTooLarge(f"request body exceeds {_MAX_BODY_BYTES} bytes")
        payload = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        return payload

    def _discard_body(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            length = 0
        if length > 0:
            try:
                self.rfile.read(length)
            except OSError:
                pass

    def do_GET(self) -> None:
        route = self._route()
        if route in ("/health", "/v1/health"):
            sidecar = self.server.sidecar
            self._write_json(
                200,
                {
                    "status": "ok",
                    "sessions": sidecar.session_count,
                    "model": sidecar.config.model,
                    "sampler_model_path": sidecar.sampler_model_path,
                    "harness": sidecar.config.harness.name,
                },
            )
            return
        self._write_json(404, {"error": {"message": "route not found"}})

    def do_POST(self) -> None:
        route = self._route()
        if not self._authorized():
            self._discard_body()
            self._write_json(401, {"error": {"message": "invalid agent token"}})
            return
        try:
            if route == "/v1/admin/sampler":
                response = self._sampler_action()
            elif route == "/v1/sessions":
                response = self.server.sidecar.begin(self._read_json())
            elif route.startswith("/v1/sessions/"):
                response = self._session_action(route)
            else:
                self._write_json(404, {"error": {"message": "route not found"}})
                return
            self._write_json(200, response)
        except _BodyTooLarge as exc:
            self._write_json(413, {"error": {"message": str(exc)}})
        except SessionNotFound:
            self._write_json(404, {"error": {"message": "session not found"}})
        except _RouteNotFound:
            self._write_json(404, {"error": {"message": "route not found"}})
        except ValueError as exc:
            self._write_json(400, {"error": {"message": str(exc)}})
        except Exception as exc:
            traceback.print_exc()
            self._write_json(500, {"error": {"message": f"{type(exc).__name__}: {exc}"}})

    def _sampler_action(self) -> dict[str, Any]:
        payload = self._read_json()
        if "model_path" not in payload:
            raise ValueError("model_path is required (null resets to the base model)")
        return self.server.sidecar.set_sampler(payload["model_path"])

    def _session_action(self, route: str) -> dict[str, Any]:
        parts = route.strip("/").split("/")
        if len(parts) != 4 or parts[0] != "v1" or parts[1] != "sessions":
            raise _RouteNotFound(route)
        session_id = unquote(parts[2])
        action = parts[3]
        if not session_id:
            raise _RouteNotFound(route)
        payload = self._read_json()
        if action == "finish":
            return self.server.sidecar.finish(session_id, payload)
        if action == "abort":
            return self.server.sidecar.abort(session_id, payload)
        raise _RouteNotFound(route)


def _sampler_model_path(config: ExternalConfig) -> str | None:
    value = config.backend.get("model_path")
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("backend.model_path must be a non-empty string")
    return value


def _required_text(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} is required")
    return value


def _optional_exit_code(payload: Mapping[str, Any]) -> int | None:
    value = payload.get("exit_code")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("exit_code must be an integer or null")
    return value


def _task_from_payload(raw: Any) -> Task:
    if not isinstance(raw, Mapping):
        raise ValueError("task must be an object")
    task_id = raw.get("id")
    instruction = raw.get("instruction")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task.id is required")
    if not isinstance(instruction, str):
        raise ValueError("task.instruction is required")
    payload = raw.get("payload", {})
    metadata = raw.get("metadata", {})
    if not isinstance(payload, Mapping):
        raise ValueError("task.payload must be an object")
    if not isinstance(metadata, Mapping):
        raise ValueError("task.metadata must be an object")
    seed = raw.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("task.seed must be an integer or null")
    return Task(
        id=task_id,
        instruction=instruction,
        payload=dict(payload),
        metadata=dict(metadata),
        seed=seed,
    )
