import subprocess
from types import SimpleNamespace

import pytest

from trailrig.contracts import Completion, Task
from trailrig.external.contracts import HarnessRun
from trailrig.external.rewards import (
    HostHumanEvalReward,
    HumanEvalReward,
    SandboxPytestReward,
)
from trailrig.external.runner import task_for_harness


def _run(tmp_path) -> HarnessRun:
    run = HarnessRun.create(
        task=SimpleNamespace(id="task"),
        group_id="task",
        sample_index=0,
        harness_name="pi",
        model_version="fake",
        workspace=str(tmp_path),
        stdout_path=str(tmp_path / "stdout.log"),
        stderr_path=str(tmp_path / "stderr.log"),
    )
    run.exit_code = 0
    run.exchanges = (
        SimpleNamespace(
            response=SimpleNamespace(
                completion=Completion(
                    text="done",
                    prompt_token_ids=(1,),
                    response_token_ids=(2,),
                    response_logprobs=(-0.1,),
                )
            )
        ),
    )
    return run


def _task() -> Task:
    return Task(
        "humaneval-test",
        "Implement add",
        {
            "verification": {
                "entry_point": "add",
                "test": (
                    "def check(candidate):\n"
                    "    assert candidate(2, 3) == 5\n"
                    "    assert candidate(-1, 1) == 0\n"
                ),
            }
        },
    )


def test_host_humaneval_reward_passes_hidden_tests(tmp_path) -> None:
    (tmp_path / "solution.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    reward = HostHumanEvalReward(timeout_seconds=5).score(_task(), _run(tmp_path))

    assert reward.success
    assert reward.total == 1.0


def test_host_humaneval_reward_rejects_dangerous_import(tmp_path) -> None:
    (tmp_path / "solution.py").write_text(
        "import os\n\ndef add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    reward = HostHumanEvalReward(timeout_seconds=5).score(_task(), _run(tmp_path))

    assert not reward.success
    assert reward.total == 0.0
    assert "import not allowed" in reward.metadata["stderr"]


def test_docker_grader_reads_the_container_workspace_path(tmp_path) -> None:
    reward = HumanEvalReward("python:3.12-slim")

    source = reward._grader_source(tmp_path / "solution.py", "add", "pass")

    assert "Path('/workspace/solution.py')" in source
    assert str(tmp_path) not in source


def test_host_grader_reads_the_host_workspace_path(tmp_path) -> None:
    reward = HostHumanEvalReward()

    source = reward._grader_source(tmp_path / "solution.py", "add", "pass")

    assert "Path('/workspace/solution.py')" not in source
    assert (tmp_path / "solution.py").as_posix() in source


def test_verification_payload_is_hidden_from_harness() -> None:
    visible = task_for_harness(_task())

    assert "verification" not in visible.payload
    assert visible.instruction == "Implement add"


def test_sandbox_pytest_reward_runs_hidden_tests(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = Task(
        "repair-task",
        "Repair the workspace",
        {
            "verification": {
                "test": "def test_ok():\n    assert 1 + 1 == 2\n",
                "files": {"support.txt": "fixture"},
            }
        },
    )
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        grader = kwargs["grader_path"]
        assert grader.is_file()
        source = grader.read_text(encoding="utf-8")
        assert "support.txt" in source
        assert "pytest.main" in source
        return subprocess.CompletedProcess(
            args=("sandbox",),
            returncode=0,
            stdout="1 passed",
            stderr="",
        )

    monkeypatch.setattr(
        "trailrig.external.sandbox_eval.run_eval_in_sandbox",
        fake_run,
    )
    reward = SandboxPytestReward("/bin/true", timeout_seconds=5).score(
        task,
        _run(tmp_path),
    )

    assert reward.success
    assert reward.total == 1.0
    assert captured["workspace"] == tmp_path
    assert not (tmp_path / ".trailrig_pytest_grade.py").exists()


def test_sandbox_pytest_reward_rejects_unsafe_auxiliary_path(tmp_path) -> None:
    task = Task(
        "repair-task",
        "Repair the workspace",
        {
            "verification": {
                "test": "def test_ok():\n    pass\n",
                "files": {"../escape.txt": "bad"},
            }
        },
    )
    reward = SandboxPytestReward("/bin/true").score(task, _run(tmp_path))

    assert not reward.success
    assert reward.total == -1.0
    assert "grader_infrastructure" in reward.metadata["error"]


def test_sandbox_pytest_reward_can_score_partial_passes(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = Task(
        "repair-task",
        "Repair the workspace",
        {"verification": {"test": "def test_ok():\n    pass\n"}},
    )

    def fake_run(**kwargs):
        del kwargs
        return subprocess.CompletedProcess(
            args=("sandbox",),
            returncode=1,
            stdout="11 failed, 1 passed in 2.0s",
            stderr="",
        )

    monkeypatch.setattr(
        "trailrig.external.sandbox_eval.run_eval_in_sandbox",
        fake_run,
    )
    reward = SandboxPytestReward("/bin/true", partial=True).score(
        task,
        _run(tmp_path),
    )

    assert not reward.success
    assert reward.total == pytest.approx(1 / 12)
    assert reward.components["partial_tests"] == pytest.approx(1 / 12)


def test_turn_limited_run_remains_training_eligible(tmp_path) -> None:
    run = _run(tmp_path)
    run.metadata = {"limited": True}
    run.finish(
        exit_code=1,
        timed_out=False,
        exchanges=run.exchanges,
        error="harness_exit_1",
    )

    assert run.eligible_for_training
