from types import SimpleNamespace

from trailrig.contracts import Completion, Task
from trailrig.external.contracts import HarnessRun
from trailrig.external.rewards import HostHumanEvalReward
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


def test_verification_payload_is_hidden_from_harness() -> None:
    visible = task_for_harness(_task())

    assert "verification" not in visible.payload
    assert visible.instruction == "Implement add"
