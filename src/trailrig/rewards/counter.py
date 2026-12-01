"""Verifiable reward for the built-in counter task."""

from __future__ import annotations

from trailrig.contracts import Episode, RewardResult, Task
from trailrig.errors import RewardError


class CounterReward:
    """Reward correct final answers and penalize failed tool calls."""

    def score(self, task: Task, episode: Episode) -> RewardResult:
        start = task.payload.get("start")
        delta = task.payload.get("delta")
        if not isinstance(start, int) or not isinstance(delta, int):
            raise RewardError("counter task payload must contain integer start and delta")

        answer_turns = [turn for turn in episode.turns if turn.action.name == "answer"]
        submitted = answer_turns[-1].action.arguments.get("value") if answer_turns else None
        correct = submitted == start + delta
        invalid_calls = sum(1 for turn in episode.turns if not turn.step.tool_result.ok)
        invalid_penalty = -0.05 * invalid_calls
        formatting_penalty = -0.05 if not answer_turns else 0.0

        components = {
            "correctness": 1.0 if correct else 0.0,
            "invalid_tool_calls": invalid_penalty,
            "missing_answer": formatting_penalty,
        }
        return RewardResult(
            total=sum(components.values()),
            components=components,
            success=correct,
            metadata={"submitted": submitted, "expected": start + delta},
        )
