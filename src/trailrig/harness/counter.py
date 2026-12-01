"""A small stateful task environment used to validate the full harness loop."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from trailrig.contracts import Action, Observation, StepResult, Task, ToolResult
from trailrig.errors import HarnessError
from trailrig.harness.base import Tool, ToolRegistry


@dataclass(slots=True)
class _CounterState:
    start: int
    total: int
    reveal_total: bool = True
    done: bool = False
    submitted: int | None = None


class CounterHarness:
    """Expose increment/answer tools over a mutable counter."""

    version = "counter-harness-v1"

    def __init__(self) -> None:
        self._state: _CounterState | None = None
        self._registry = ToolRegistry()
        self._registry.register(
            Tool(
                name="increment",
                description="Increase the current total.",
                input_schema={
                    "type": "object",
                    "properties": {"amount": {"type": "integer"}},
                    "required": ["amount"],
                },
                handler=self._increment,
            )
        )
        self._registry.register(
            Tool(
                name="answer",
                description="Submit the final total and end the episode.",
                input_schema={
                    "type": "object",
                    "properties": {"value": {"type": "integer"}},
                    "required": ["value"],
                },
                handler=self._answer,
            )
        )

    @property
    def schemas(self) -> tuple[Mapping[str, Any], ...]:
        return self._registry.schemas

    def reset(self, task: Task) -> Observation:
        start = task.payload.get("start", 0)
        if not isinstance(start, int) or isinstance(start, bool):
            raise HarnessError("counter task payload.start must be an integer")
        reveal_total = bool(task.payload.get("reveal_total", True))
        self._state = _CounterState(
            start=start,
            total=start,
            reveal_total=reveal_total,
        )
        initial_data = {"total": start} if reveal_total else {}
        return Observation(
            content=json.dumps(
                {
                    **initial_data,
                    "tools": list(self._registry.schemas),
                }
            ),
            done=False,
            data=initial_data,
        )

    def step(self, action: Action) -> StepResult:
        if self._state is None:
            raise HarnessError("harness must be reset before step")
        started = time.perf_counter()
        tool_result = self._registry.execute(action.name, action.arguments)
        latency_ms = (time.perf_counter() - started) * 1000
        observation = Observation(
            content=tool_result.content,
            done=self._state.done,
            data=dict(tool_result.data),
            artifacts=tool_result.artifacts,
        )
        return StepResult(
            observation=observation,
            tool_result=tool_result,
            latency_ms=latency_ms,
        )

    def close(self) -> None:
        self._state = None

    def _current_state(self) -> _CounterState:
        if self._state is None:
            raise HarnessError("harness is not active")
        return self._state

    def _increment(self, arguments: Mapping[str, Any]) -> ToolResult:
        state = self._current_state()
        if state.done:
            return ToolResult(False, "The episode is already finished.", error="episode_done")
        amount = arguments.get("amount")
        if not isinstance(amount, int) or isinstance(amount, bool):
            return ToolResult(False, "amount must be an integer.", error="invalid_argument")
        state.total += amount
        data = {"total": state.total} if state.reveal_total else {"status": "incremented"}
        return ToolResult(
            True,
            json.dumps(data),
            data=data,
        )

    def _answer(self, arguments: Mapping[str, Any]) -> ToolResult:
        state = self._current_state()
        if state.done:
            return ToolResult(False, "The episode is already finished.", error="episode_done")
        value = arguments.get("value")
        if not isinstance(value, int) or isinstance(value, bool):
            return ToolResult(False, "value must be an integer.", error="invalid_argument")
        state.submitted = value
        state.done = True
        data = (
            {"submitted": value, "total": state.total}
            if state.reveal_total
            else {"submitted": value}
        )
        return ToolResult(
            True,
            json.dumps(data),
            data=data,
        )
