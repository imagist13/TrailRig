from __future__ import annotations

from pathlib import Path

from trailrig import __version__
from trailrig.api import API_VERSION, DeveloperConfig, inspect, run
from trailrig.developer.service import doctor_payload, init_project


def test_public_api_exposes_developer_contracts() -> None:
    assert API_VERSION == "0.5"
    assert __version__ == "0.5.0"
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
