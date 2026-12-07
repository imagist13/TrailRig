"""Tests for the Go static-shard orchestrator.

These tests never start the Go binaries or the Python sidecars: the runtime is
Linux-only and is covered by the Go integration tests. They pin the control
plane contract, result collection, path confinement, wait helpers and the
training gates the orchestrator applies before spawning anything.
"""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from trailrig.contracts import RewardResult, Task
from trailrig.control.go_distributed import (
    _push_sampler,
    _selected_tasks,
    _wait_for_experiment,
    _wait_for_registration,
    build_experiment_submission,
    collect_harness_runs,
    run_go_distributed,
)
from trailrig.errors import ConfigurationError
from trailrig.external.config import ExternalConfig
from trailrig.external.contracts import HarnessRun

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "external_counter.json"


def _config() -> ExternalConfig:
    return ExternalConfig.load(CONFIG_PATH)


def _make_run(
    tmp_path: Path,
    *,
    task_id: str = "external-counter-001",
    sample_index: int = 0,
    reward: float = 1.0,
    error: str | None = None,
    exit_code: int | None = 0,
) -> HarnessRun:
    run = HarnessRun.create(
        task=Task(id=task_id, instruction="Add 4"),
        group_id=task_id,
        sample_index=sample_index,
        harness_name="counter-python",
        model_version="scripted",
        workspace=str(tmp_path / "workspace"),
        stdout_path=str(tmp_path / "stdout.log"),
        stderr_path=str(tmp_path / "stderr.log"),
    )
    run.finish(exit_code=exit_code, timed_out=False, exchanges=(), error=error)
    run.record_reward(
        RewardResult(
            total=reward,
            components={"task": reward},
            success=reward > 0,
        )
    )
    return run


def _write_run(run_dir: Path, run: HarnessRun) -> Path:
    path = run_dir / "agent-results" / f"{run.id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run.to_dict(), indent=2), encoding="utf-8")
    return path


def _episode(
    episode_id: str,
    *,
    task_id: str = "external-counter-001",
    status: str = "completed",
    result_path: str | None = None,
    error: str = "",
    reward: float = 1.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "episode_id": episode_id,
        "task_id": task_id,
        "group_id": task_id,
        "sample_index": 0,
        "shard_index": 0,
        "status": status,
        "reward": reward,
        "error": error,
    }
    if result_path is not None:
        payload["result_path"] = result_path
    return payload


def test_build_experiment_submission_uses_one_group_per_task() -> None:
    tasks = [
        Task(id="a", instruction="first"),
        Task(id="b", instruction="second", payload={"x": 1}),
    ]
    submission = build_experiment_submission("exp-1", tasks, shard_count=2, group_size=3)

    assert submission["experiment_id"] == "exp-1"
    assert submission["shard_count"] == 2
    assert submission["group_size"] == 3
    assert [entry["task_id"] for entry in submission["tasks"]] == ["a", "b"]
    assert [entry["group_id"] for entry in submission["tasks"]] == ["a", "b"]
    assert submission["tasks"][1]["task"]["payload"] == {"x": 1}


def test_collect_harness_runs_loads_sidecar_records_and_synthesizes_failures(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    stored = _make_run(tmp_path, reward=2.5)
    stored_path = _write_run(run_dir, stored)

    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_make_run(tmp_path).to_dict()), encoding="utf-8")
    missing_inside = run_dir / "agent-results" / "nope.json"

    summary = {
        "results": [
            _episode("episode-ok", result_path=str(stored_path)),
            _episode(
                "episode-failed",
                status="failed",
                error="begin session: connection refused",
                reward=0.0,
            ),
            _episode("episode-outside", result_path=str(outside)),
            _episode("episode-missing", result_path=str(missing_inside)),
        ]
    }
    runs = collect_harness_runs(
        summary,
        tasks=[Task(id="external-counter-001", instruction="Add 4")],
        run_dir=run_dir,
        config=_config(),
    )

    assert len(runs) == 4
    loaded, failed, escaped, missing = runs
    assert loaded.id == stored.id
    assert loaded.total_reward == pytest.approx(2.5)
    assert loaded.success is True

    for run, expected_error in (
        (failed, "begin session: connection refused"),
        (escaped, "episode_completed_without_result"),
        (missing, "episode_completed_without_result"),
    ):
        assert run.id != stored.id
        assert run.total_reward == -1.0
        assert run.success is False
        assert run.error == expected_error
        assert run.metadata["synthetic_failure"] is True
        assert not run.eligible_for_training


def test_collect_harness_runs_rejects_a_summary_without_results() -> None:
    with pytest.raises(ConfigurationError, match="no result list"):
        collect_harness_runs({}, tasks=[], run_dir=Path("run"), config=_config())


def test_selected_tasks_filters_split_task_and_limit(tmp_path: Path) -> None:
    task_file = tmp_path / "tasks.json"
    task_file.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "id": "train-1",
                        "instruction": "a",
                        "metadata": {"split": "train"},
                    },
                    {
                        "id": "train-2",
                        "instruction": "b",
                        "metadata": {"split": "train"},
                    },
                    {
                        "id": "dev-1",
                        "instruction": "c",
                        "metadata": {"split": "dev"},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    config = replace(_config(), task_file=task_file, task_split="train", max_tasks=None)

    assert [task.id for task in _selected_tasks(config, max_tasks=None, task_id=None)] == [
        "train-1",
        "train-2",
    ]
    assert [task.id for task in _selected_tasks(config, max_tasks=1, task_id=None)] == ["train-1"]
    assert [task.id for task in _selected_tasks(config, max_tasks=None, task_id="train-2")] == [
        "train-2"
    ]

    dev_config = replace(config, task_split="dev")
    assert [task.id for task in _selected_tasks(dev_config, max_tasks=None, task_id=None)] == [
        "dev-1"
    ]

    with pytest.raises(ConfigurationError, match="no tasks matched"):
        _selected_tasks(replace(config, task_split="test"), max_tasks=None, task_id=None)


def _server(payloads: dict[str, Any]) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            body = payloads.get(self.path)
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
            data = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}"


def test_wait_for_registration_requires_every_shard() -> None:
    server, base = _server(
        {
            "/v1/workers": {
                "workers": [
                    {"worker_id": "w0", "shard_index": 0, "status": "active"},
                    {"worker_id": "w1", "shard_index": 1, "status": "active"},
                ]
            }
        }
    )
    try:
        workers = _wait_for_registration(base, "token", {0, 1}, 5.0)
    finally:
        server.shutdown()
        server.server_close()
    assert {worker["worker_id"] for worker in workers} == {"w0", "w1"}


def test_wait_for_registration_times_out_when_a_shard_is_missing() -> None:
    server, base = _server(
        {"/v1/workers": {"workers": [{"worker_id": "w0", "shard_index": 0, "status": "active"}]}}
    )
    try:
        with pytest.raises(ConfigurationError, match="did not register"):
            _wait_for_registration(base, "", {0, 1}, 0.3)
    finally:
        server.shutdown()
        server.server_close()


def test_wait_for_experiment_returns_a_terminal_summary() -> None:
    server, base = _server({"/v1/experiments/exp-1": {"terminal": True, "results": []}})
    try:
        summary = _wait_for_experiment(base, "token", "exp-1", 5.0)
    finally:
        server.shutdown()
        server.server_close()
    assert summary["terminal"] is True


def test_wait_for_experiment_times_out() -> None:
    server, base = _server({"/v1/experiments/exp-1": {"terminal": False}})
    try:
        with pytest.raises(ConfigurationError, match="did not become terminal"):
            _wait_for_experiment(base, "", "exp-1", 0.3)
    finally:
        server.shutdown()
        server.server_close()


def test_push_sampler_updates_every_sidecar() -> None:
    received: list[dict[str, Any]] = []
    auth_headers: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            length = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(length) or b"{}"))
            auth_headers.append(self.headers.get("Authorization", ""))
            body = json.dumps(
                {"model_path": received[-1].get("model_path"), "model": "sampled"}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    base = f"http://{host}:{port}"
    checkpoint = "trio://run/sampler_weights/step-2"
    try:
        pushed = _push_sampler(
            [{"agent_url": base}, {"agent_url": base + "/"}],
            "secret",
            checkpoint,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert received == [{"model_path": checkpoint}] * 2
    assert auth_headers == ["Bearer secret", "Bearer secret"]
    assert [item["model_path"] for item in pushed] == [checkpoint] * 2
    assert all(item["agent_url"] == base for item in pushed)


def test_push_sampler_reports_a_rejected_push() -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            body = b'{"error": {"message": "unsupported backend"}}'
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        with pytest.raises(ConfigurationError, match="sidecar rejected"):
            _push_sampler(
                [{"agent_url": f"http://{host}:{port}"}],
                "",
                "trio://run/sampler_weights/step-2",
            )
    finally:
        server.shutdown()
        server.server_close()


def test_training_requires_the_pytrio_backend() -> None:
    with pytest.raises(ConfigurationError, match="requires backend.kind=pytrio"):
        run_go_distributed(config_path=CONFIG_PATH, workers=2)


def test_multi_step_options_are_validated_before_spawning() -> None:
    with pytest.raises(ConfigurationError, match="--steps must be positive"):
        run_go_distributed(config_path=CONFIG_PATH, workers=1, steps=0)
    with pytest.raises(ConfigurationError, match="--save-every must be positive"):
        run_go_distributed(config_path=CONFIG_PATH, workers=1, save_every=0)
    with pytest.raises(ConfigurationError, match="requires training"):
        run_go_distributed(config_path=CONFIG_PATH, workers=1, train=False, steps=2)
    with pytest.raises(ConfigurationError, match="--seed must not be negative"):
        run_go_distributed(config_path=CONFIG_PATH, workers=1, seed=-1)


def test_training_rejects_a_model_path_continuation(tmp_path: Path) -> None:
    task_file = PROJECT_ROOT / "tasks" / "external_counter.json"
    config_path = tmp_path / "configs" / "go.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        json.dumps(
            {
                "task_file": str(task_file),
                "output_dir": str(tmp_path / "runs"),
                "group_size": 2,
                "backend": {"kind": "pytrio", "model": "Qwen/Qwen3.5-4B"},
                "harness": {
                    "name": "counter-python",
                    "command": ["python", "{project_root}/harness.py"],
                    "result_file": "trailrig_result.json",
                    "timeout_seconds": 60,
                },
                "training": {"algorithm": "grpo", "optimizer": "dry_run"},
                "reward": {"kind": "counter"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="does not continue"):
        run_go_distributed(
            config_path=config_path,
            workers=1,
            model_path="checkpoints/step-1",
        )


def test_invalid_split_is_rejected_before_spawning(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="--split"):
        run_go_distributed(config_path=CONFIG_PATH, workers=1, split="bogus")


def test_invalid_worker_count_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="--workers"):
        run_go_distributed(config_path=tmp_path / "missing.json", workers=0)
