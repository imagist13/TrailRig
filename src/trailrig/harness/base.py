"""Harness contracts and action dispatch."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from trailrig.contracts import Action, Observation, StepResult, Task, ToolResult


class Harness(Protocol):
    """Isolate one task environment and mediate all agent actions."""

    version: str

    def reset(self, task: Task) -> Observation: ...

    def step(self, action: Action) -> StepResult: ...

    def close(self) -> None: ...


ToolHandler = Callable[[Mapping[str, Any]], ToolResult]


@dataclass(frozen=True, slots=True)
class Tool:
    """A named function exposed to the actor."""

    name: str
    description: str
    input_schema: Mapping[str, Any]
    handler: ToolHandler

    def invoke(self, arguments: Mapping[str, Any]) -> ToolResult:
        return self.handler(arguments)


class ToolRegistry:
    """Validate and dispatch tool calls registered by a harness."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    @property
    def schemas(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in self._tools.values()
        )

    def execute(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                ok=False,
                content=f"Unknown tool '{name}'. Available tools: {', '.join(self._tools)}",
                error="unknown_tool",
            )
        try:
            return tool.invoke(arguments)
        except Exception as exc:
            return ToolResult(
                ok=False,
                content=f"Tool '{name}' failed: {exc}",
                error="tool_exception",
            )
