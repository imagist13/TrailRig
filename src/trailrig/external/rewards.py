"""Rewards for the external Counter harness smoke."""

from __future__ import annotations

from pathlib import Path

from trailrig.contracts import RewardResult, Task
from trailrig.external.contracts import HarnessRun


class ExternalCounterReward:
    """Verify the harness result independently from the model response."""

    def score(self, task: Task, run: HarnessRun) -> RewardResult:
        if not run.eligible_for_training:
            return RewardResult(
                total=-1.0,
                components={"infrastructure": -1.0},
                success=False,
                metadata={"error": run.error, "timed_out": run.timed_out},
            )
        start = task.payload.get("start")
        delta = task.payload.get("delta")
        answer = run.result.get("answer")
        if not isinstance(start, int) or not isinstance(delta, int):
            return RewardResult(total=0.0, success=False, metadata={"error": "invalid_task"})
        correct = isinstance(answer, int) and answer == start + delta
        invalid_actions = run.result.get("invalid_tool_calls", 0)
        invalid_count = invalid_actions if isinstance(invalid_actions, int) else 0
        components = {
            "correctness": 1.0 if correct else 0.0,
            "invalid_tool_calls": -0.05 * invalid_count,
        }
        return RewardResult(
            total=sum(components.values()),
            components=components,
            success=correct,
            metadata={"answer": answer, "expected": start + delta},
        )


class PiArtifactReward:
    """Verify files produced by Pi in its isolated workspace."""

    def score(self, task: Task, run: HarnessRun) -> RewardResult:
        if not run.eligible_for_training:
            return RewardResult(
                total=-1.0,
                components={"infrastructure": -1.0},
                success=False,
                metadata={"error": run.error, "timed_out": run.timed_out},
            )
        expected_files = task.payload.get("expected_files", {})
        if not isinstance(expected_files, dict):
            return RewardResult(
                total=0.0,
                components={"invalid_task": 0.0},
                success=False,
                metadata={"error": "expected_files must be an object"},
            )

        workspace = Path(run.workspace)
        missing: list[str] = []
        mismatched: dict[str, dict[str, str]] = {}
        for relative_path, expected_content in expected_files.items():
            path = workspace / str(relative_path)
            if not path.is_file():
                missing.append(str(relative_path))
                continue
            actual = path.read_text(encoding="utf-8", errors="replace").strip()
            expected = str(expected_content).strip()
            if actual != expected:
                mismatched[str(relative_path)] = {
                    "expected": expected,
                    "actual": actual,
                }
        correct = not missing and not mismatched
        return RewardResult(
            total=1.0 if correct else 0.0,
            components={"correctness": 1.0 if correct else 0.0},
            success=correct,
            metadata={
                "missing_files": missing,
                "mismatched_files": mismatched,
            },
        )
