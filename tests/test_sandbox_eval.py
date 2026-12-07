"""Tests for the Docker-less HumanEval sandbox reward."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from trailrig.errors import ConfigurationError
from trailrig.external import sandbox_eval
from trailrig.external.config import ExternalConfig
from trailrig.external.factories import create_reward
from trailrig.external.rewards import SandboxHumanEvalReward, SandboxPytestReward
from trailrig.external.sandbox_eval import build_eval_spec

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "external_counter.json"


def test_eval_spec_mounts_workspace_read_only_without_network(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()

    spec = build_eval_spec(
        workspace=workspace,
        command=("python3", "-I", "/workspace/.trailrig_grade.py"),
        tmp_dir=tmp_dir,
        timeout_seconds=15,
    )

    assert spec["network"] == "none"
    assert spec["workdir"] == "/workspace"
    assert spec["limits"]["memory_bytes"] == sandbox_eval.DEFAULT_MEMORY_BYTES
    mounts = {mount["target"]: mount for mount in spec["mounts"]}
    assert mounts["/workspace"]["read_only"] is True
    assert mounts["/workspace"]["source"] == str(workspace.resolve())
    assert mounts["/tmp"]["read_only"] is False
    assert all(mount["source"] for mount in spec["mounts"])


def test_eval_spec_can_make_workspace_writable(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()

    spec = build_eval_spec(
        workspace=workspace,
        command=("python3", "-I", "/workspace/.trailrig_grade.py"),
        tmp_dir=tmp_dir,
        timeout_seconds=15,
        readonly_workspace=False,
    )

    mounts = {mount["target"]: mount for mount in spec["mounts"]}
    assert mounts["/workspace"]["read_only"] is False


def test_invoke_maps_sandbox_json_to_completed_process(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(*args: object, **kwargs: object) -> SimpleNamespace:
        assert args[0][1:] == ("run", "--spec", "-")
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {"exit_code": 3, "timed_out": False, "stdout": "out", "stderr": "err"}
            ),
            stderr="",
        )

    monkeypatch.setattr(sandbox_eval.subprocess, "run", fake_run)
    completed = sandbox_eval._invoke_sandbox("trailrig-sandbox", {}, 5)
    assert completed.returncode == 3
    assert completed.stdout == "out"
    assert completed.stderr == "err"


def test_invoke_rejects_runtime_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(*args: object, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(returncode=1, stdout="", stderr="mount: denied")

    monkeypatch.setattr(sandbox_eval.subprocess, "run", fake_run)
    with pytest.raises(OSError, match="mount: denied"):
        sandbox_eval._invoke_sandbox("trailrig-sandbox", {}, 5)


def test_invoke_maps_sandbox_timeout_to_test_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(*args: object, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"exit_code": -1, "timed_out": True}),
            stderr="",
        )

    monkeypatch.setattr(sandbox_eval.subprocess, "run", fake_run)
    with pytest.raises(subprocess.TimeoutExpired):
        sandbox_eval._invoke_sandbox("trailrig-sandbox", {}, 5)


def test_sandbox_grader_reads_the_container_workspace_path(tmp_path: Path) -> None:
    reward = SandboxHumanEvalReward("/usr/local/bin/trailrig-sandbox")

    source = reward._grader_source(tmp_path / "solution.py", "f", "pass")

    assert "Path('/workspace/solution.py')" in source
    assert str(tmp_path) not in source


def test_sandbox_reward_delegates_to_the_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, object] = {}

    def fake_run_eval(**kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.update(kwargs)
        return subprocess.CompletedProcess(args=(), returncode=0, stdout="", stderr="")

    monkeypatch.setattr("trailrig.external.sandbox_eval.run_eval_in_sandbox", fake_run_eval)
    reward = SandboxHumanEvalReward(
        "/usr/local/bin/trailrig-sandbox",
        timeout_seconds=9,
        memory_bytes=1234,
    )
    grader = tmp_path / ".trailrig_grade.py"
    grader.write_text("", encoding="utf-8")

    completed = reward._run_grader(grader, tmp_path)

    assert completed.returncode == 0
    assert calls["sandbox_binary"] == "/usr/local/bin/trailrig-sandbox"
    assert calls["timeout_seconds"] == 9
    assert calls["memory_bytes"] == 1234


def test_factory_builds_the_sandbox_reward(tmp_path: Path) -> None:
    binary = tmp_path / "trailrig-sandbox"
    binary.write_text("", encoding="utf-8")
    config = ExternalConfig.load(CONFIG_PATH)
    config = replace(
        config,
        reward={
            "kind": "sandbox_humaneval",
            "sandbox_binary": str(binary),
            "timeout_seconds": 7,
        },
    )

    reward = create_reward(config)

    assert isinstance(reward, SandboxHumanEvalReward)
    assert reward.timeout_seconds == 7
    assert reward.sandbox_binary == str(binary)


def test_factory_builds_the_generic_pytest_reward(tmp_path: Path) -> None:
    binary = tmp_path / "trailrig-sandbox"
    binary.write_text("", encoding="utf-8")
    config = ExternalConfig.load(CONFIG_PATH)
    config = replace(
        config,
        reward={
            "kind": "sandbox_pytest",
            "sandbox_binary": str(binary),
            "timeout_seconds": 45,
            "pids": 96,
        },
    )

    reward = create_reward(config)

    assert isinstance(reward, SandboxPytestReward)
    assert reward.timeout_seconds == 45
    assert reward.pids == 96


def test_factory_rejects_a_missing_sandbox_binary(tmp_path: Path) -> None:
    config = ExternalConfig.load(CONFIG_PATH)
    config = replace(
        config,
        reward={"kind": "sandbox_humaneval", "sandbox_binary": str(tmp_path / "missing")},
    )

    with pytest.raises(ConfigurationError, match="does not exist"):
        create_reward(config)
