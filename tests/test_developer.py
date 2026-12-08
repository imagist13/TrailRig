from __future__ import annotations

from pathlib import Path

import yaml

from trailrig import __version__
from trailrig.api import API_VERSION, DeveloperConfig, inspect, run
from trailrig.developer import service as developer_service
from trailrig.developer.service import doctor_payload, init_project


def test_public_api_exposes_developer_contracts() -> None:
    assert API_VERSION == "0.5"
    assert __version__ == "0.5.2"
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


def test_project_can_override_model_backend(tmp_path: Path) -> None:
    project = init_project(tmp_path / "backend-plugin", name="backend-plugin")
    (project / "backend_plugin.py").write_text(
        """
import json
import re

from trailrig.api import Completion, GatewayCompletion


class DemoBackend:
    model_version = "demo-backend"

    def complete(self, request, *, session_id="default"):
        text = "\\n".join(str(message.get("content", "")) for message in request.messages)
        match = re.search(r"Start at (-?\\d+).*Add (-?\\d+)", text, re.DOTALL | re.IGNORECASE)
        if match is None:
            raise ValueError("test backend could not read task")
        payload = {"tool": "answer", "arguments": {"value": int(match[1]) + int(match[2])}}
        response = json.dumps(payload)
        return GatewayCompletion(
            completion=Completion(
                text=response,
                prompt_token_ids=(1, 2),
                response_token_ids=(3, 4),
                response_logprobs=(-0.1, -0.1),
            )
        )
""",
        encoding="utf-8",
    )
    config_path = project / "trailrig.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["backend"] = {
        "kind": "python",
        "class": "backend_plugin:DemoBackend",
        "model": "demo-backend",
    }
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    doctor = doctor_payload(config_path)
    payload = run(config_path)

    assert doctor["ok"] is True
    assert any(check["name"] == "backend plugin" and check["ok"] for check in doctor["checks"])
    assert any(check["name"] == "reward plugin" and check["ok"] for check in doctor["checks"])
    assert payload["summary"]["success_rate"] == 1.0
