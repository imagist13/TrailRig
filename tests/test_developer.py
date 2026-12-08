from __future__ import annotations

from pathlib import Path

from trailrig import __version__
from trailrig.api import API_VERSION, DeveloperConfig, inspect, run
from trailrig.developer import service as developer_service
from trailrig.developer.service import doctor_payload, init_project


def test_public_api_exposes_developer_contracts() -> None:
    assert API_VERSION == "0.5"
    assert __version__ == "0.5.1"
    assert callable(run)
    assert callable(inspect)
    assert DeveloperConfig.__module__ == "trailrig.developer.config"


def test_developer_template_loads_and_reports_ready(tmp_path: Path) -> None:
    project = init_project(tmp_path / "demo-agent", name="demo-agent")

    assert (project / "trailrig.yaml").is_file()
    assert (project / "harness.py").is_file()
    assert (project / "tasks" / "counter.json").is_file()
    config = DeveloperConfig.load(project / "trailrig.yaml")
    assert config.name == "demo-agent"
    assert config.backend["kind"] == "scripted_counter"
    assert config.runtime["mode"] == "sandbox"
    assert config.harness.command[0]

    doctor = doctor_payload(project / "trailrig.yaml")
    assert doctor["ok"] is True
    assert all(check["ok"] for check in doctor["checks"] if check["required"])


def test_developer_project_runs_and_can_be_inspected(tmp_path: Path) -> None:
    project = init_project(tmp_path / "agent", name="agent")

    payload = run(project / "trailrig.yaml")
    run_dir = Path(str(payload["run_dir"]))
    inspection = inspect(run_dir)

    assert payload["summary"]["success_rate"] == 1.0
    assert payload["failed"] == []
    assert inspection["runs"] == 1
    assert inspection["failures"] == []
    assert (run_dir / "harness_runs.jsonl").is_file()
    assert (run_dir / "harness_runs" / "index.json").is_file()
    assert (run_dir / "metrics.jsonl").is_file()


def test_sandbox_run_reuses_go_distributed_training_path(
    tmp_path: Path,
    monkeypatch,
) -> None:
    project = init_project(tmp_path / "train-agent", name="train-agent")
    captured: dict[str, object] = {}

    def fake_run_go_distributed(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"run_dir": "sandbox-run", "steps": kwargs["steps"]}

    monkeypatch.setattr(developer_service.sys, "platform", "linux")
    monkeypatch.setattr(
        "trailrig.control.go_distributed.run_go_distributed",
        fake_run_go_distributed,
    )

    payload = developer_service.run_application(
        project / "trailrig.yaml",
        train=True,
        max_tasks=1,
        steps=2,
        seed=42,
    )

    assert payload["run_dir"] == "sandbox-run"
    assert captured["train"] is True
    assert captured["steps"] == 2
    assert captured["seed"] == 42
    assert captured["workers"] == 1
    assert captured["capacity"] == 1
    assert Path(str(captured["config_path"])).suffix == ".json"
