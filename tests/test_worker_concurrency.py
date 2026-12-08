from __future__ import annotations

import threading
from types import SimpleNamespace

from trailrig.contracts import RewardResult, Task
from trailrig.control import worker as worker_module
from trailrig.external.contracts import HarnessRun


class _Response:
    def __init__(self, payload: dict[str, object] | None = None) -> None:
        self._payload = payload or {}

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return self._payload


class _Client:
    def __init__(self, jobs: list[dict[str, object]]) -> None:
        self._jobs = jobs
        self._lock = threading.Lock()
        self.completed: list[str] = []

    def __enter__(self):
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def post(
        self,
        url: str,
        *,
        json: dict[str, object],
        params: dict[str, str] | None = None,
    ) -> _Response:
        del json
        if url.endswith("/v1/episodes/claim"):
            with self._lock:
                job = self._jobs.pop(0) if self._jobs else None
            return _Response({"job": job})
        if "/complete" in url:
            assert params is not None
            with self._lock:
                self.completed.append(params["worker_id"])
        return _Response({"status": "ok"})


class _Gateway:
    def __init__(self, _backend: object) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class _Reward:
    def score(self, _task: Task, _run: HarnessRun) -> RewardResult:
        return RewardResult(total=1.0, components={"task": 1.0}, success=True)


def test_worker_capacity_runs_episodes_concurrently(tmp_path, monkeypatch) -> None:
    jobs = [
        {
            "episode_id": f"episode-{index}",
            "task_id": "task",
            "instruction": "solve",
            "payload": {},
            "task_metadata": {},
            "group_id": "task",
            "sample_index": index,
        }
        for index in range(2)
    ]
    client = _Client(jobs)
    activity_lock = threading.Lock()
    both_active = threading.Event()
    active = 0
    peak = 0

    class _Runner:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def run(self, task: Task, *, group_id: str, sample_index: int) -> HarnessRun:
            nonlocal active, peak
            with activity_lock:
                active += 1
                peak = max(peak, active)
                if active == 2:
                    both_active.set()
            assert both_active.wait(timeout=2)
            with activity_lock:
                active -= 1
            run = HarnessRun.create(
                task=task,
                group_id=group_id,
                sample_index=sample_index,
                harness_name="fake",
                model_version="fake",
                workspace=str(tmp_path / "workspace"),
                stdout_path=str(tmp_path / "stdout.log"),
                stderr_path=str(tmp_path / "stderr.log"),
            )
            run.finish(exit_code=0, timed_out=False, exchanges=())
            return run

    config = SimpleNamespace(
        backend={"kind": "pytrio"},
        output_dir=tmp_path / "output",
        harness=SimpleNamespace(timeout_seconds=60),
        model="fake",
    )
    monkeypatch.setattr(worker_module.ExternalConfig, "load", lambda _path: config)
    monkeypatch.setattr(worker_module, "create_backend", lambda *_args, **_kwargs: (object(), None))
    monkeypatch.setattr(worker_module, "create_reward", lambda _config: _Reward())
    monkeypatch.setattr(worker_module, "LocalHarnessRunner", _Runner)
    monkeypatch.setattr(worker_module, "ModelGateway", _Gateway)
    monkeypatch.setattr(worker_module.httpx, "Client", lambda **_kwargs: client)

    worker_module.run_worker(
        coordinator="http://control",
        config_path=tmp_path / "config.json",
        worker_id="worker",
        capacity=2,
        max_jobs=2,
        poll_seconds=0.01,
    )

    assert peak == 2
    assert len(client.completed) == 2
