from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from scripts import run_humaneval_statistical
from trailrig.contracts import RewardResult, Task
from trailrig.errors import ConfigurationError
from trailrig.experiments.protocol import (
    analyze_heldout,
    command_plan,
    load_heldout_protocol,
    protocol_fingerprint,
    seal_protocol,
    verify_protocol,
)
from trailrig.external.contracts import HarnessRun

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = PROJECT_ROOT / "configs" / "pi_humaneval_heldout_v1.json"


def _protocol():
    return load_heldout_protocol(PROTOCOL_PATH)


def _run(
    tmp_path: Path,
    *,
    task_id: str,
    sample_index: int,
    success: bool,
    infrastructure: bool = False,
) -> HarnessRun:
    run = HarnessRun.create(
        task=Task(id=task_id, instruction="held-out task"),
        group_id=task_id,
        sample_index=sample_index,
        harness_name="pi-1.5.2",
        model_version="Qwen/Qwen3.5-4B",
        workspace=str(tmp_path / task_id / str(sample_index)),
        stdout_path=str(tmp_path / "stdout.log"),
        stderr_path=str(tmp_path / "stderr.log"),
    )
    run.finish(
        exit_code=None if infrastructure else 0,
        timed_out=False,
        exchanges=(),
        error="infrastructure" if infrastructure else None,
    )
    reward = -1.0 if infrastructure else float(success)
    run.record_reward(
        RewardResult(
            total=reward,
            components={"infrastructure": reward} if infrastructure else {"task": reward},
            success=success and not infrastructure,
        )
    )
    return run


def _model_runs(
    tmp_path: Path,
    protocol,
    *,
    successes_by_task: dict[str, int],
) -> list[HarnessRun]:
    runs = []
    for task_id in protocol.evaluation.task_ids:
        successes = successes_by_task.get(task_id, 0)
        for sample_index in range(protocol.group_size):
            runs.append(
                _run(
                    tmp_path,
                    task_id=task_id,
                    sample_index=sample_index,
                    success=sample_index < successes,
                )
            )
    return runs


def test_protocol_freezes_six_training_and_sixteen_heldout_tasks() -> None:
    protocol = _protocol()

    assert len(protocol.train.task_ids) == 6
    assert len(protocol.evaluation.task_ids) == 16
    assert not set(protocol.train.task_ids) & set(protocol.evaluation.task_ids)
    assert protocol.expected_total_episodes == 288
    assert len(protocol_fingerprint(protocol)) == 64


def test_protocol_lock_rejects_a_changed_protocol(tmp_path: Path) -> None:
    protocol = _protocol()
    lock = seal_protocol(protocol, tmp_path)
    assert verify_protocol(protocol, tmp_path / "protocol.lock.json") == lock

    changed = replace(protocol, seeds=(*protocol.seeds, 44))
    with pytest.raises(ConfigurationError, match="changed after pre-registration"):
        verify_protocol(changed, tmp_path / "protocol.lock.json")


def test_command_plan_uses_only_the_go_backend_and_explicit_seed(tmp_path: Path) -> None:
    steps = command_plan(_protocol(), tmp_path)

    assert [step["name"] for step in steps] == [
        "evaluate-base",
        "train-seed-42",
        "evaluate-seed-42",
        "train-seed-43",
        "evaluate-seed-43",
    ]
    for step in steps:
        assert "go-distributed" in step["command"]
        assert "distributed-smoke" not in step["command"]
    assert "--seed" in steps[1]["command"]
    assert steps[1]["command"][steps[1]["command"].index("--seed") + 1] == "42"


def test_analysis_compares_paired_task_rates_across_seeds(tmp_path: Path) -> None:
    protocol = _protocol()
    base = _model_runs(
        tmp_path,
        protocol,
        successes_by_task={task_id: 1 for task_id in protocol.evaluation.task_ids},
    )
    adapter = _model_runs(
        tmp_path,
        protocol,
        successes_by_task={task_id: 4 for task_id in protocol.evaluation.task_ids},
    )

    result = analyze_heldout(
        protocol,
        {"base": base, "seed-42": adapter, "seed-43": adapter},
    )

    assert result["test_tasks"] == 16
    assert result["base_mean_task_rate"] == pytest.approx(0.25)
    assert result["adapter_mean_task_rate"] == pytest.approx(1.0)
    assert result["mean_paired_difference"] == pytest.approx(0.75)
    assert result["bootstrap_95_ci"] == [pytest.approx(0.75), pytest.approx(0.75)]
    assert result["accepted"] is True
    assert all(delta > 0 for delta in result["seed_deltas"].values())


def test_analysis_rejects_a_severe_task_regression(tmp_path: Path) -> None:
    protocol = _protocol()
    base = _model_runs(
        tmp_path,
        protocol,
        successes_by_task={task_id: 4 for task_id in protocol.evaluation.task_ids},
    )
    adapter = _model_runs(
        tmp_path,
        protocol,
        successes_by_task={task_id: 2 for task_id in protocol.evaluation.task_ids},
    )

    result = analyze_heldout(
        protocol,
        {"base": base, "seed-42": adapter, "seed-43": adapter},
    )

    assert result["accepted"] is False
    assert result["criteria"]["no_task_regression_beyond_limit"] is False
    assert result["worst_task"]["difference"] == pytest.approx(-0.5)


def test_analysis_requires_the_declared_number_of_attempts(tmp_path: Path) -> None:
    protocol = _protocol()
    base = _model_runs(tmp_path, protocol, successes_by_task={})
    base.pop()
    adapter = _model_runs(tmp_path, protocol, successes_by_task={})

    with pytest.raises(ConfigurationError, match="attempts"):
        analyze_heldout(
            protocol,
            {"base": base, "seed-42": adapter, "seed-43": adapter},
        )


def test_script_defaults_to_a_cost_free_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_if_executed(**_kwargs):
        pytest.fail("dry-run executed a model command")

    monkeypatch.setattr(run_humaneval_statistical, "run_go_distributed", fail_if_executed)
    assert run_humaneval_statistical.main(["--state-dir", str(tmp_path)]) == 0

    output = json.loads(capsys.readouterr().out)
    assert output["execution"] == "dry-run"
    assert output["budget_approval_required"] is True
    assert len(output["commands"]) == 5
