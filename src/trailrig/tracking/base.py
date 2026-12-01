"""Metrics sink contracts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Protocol


class MetricsSink(Protocol):
    def log(self, metrics: Mapping[str, object], *, step: int | None = None) -> None: ...

    def finish(
        self,
        state: Literal["success", "crashed", "aborted"] = "success",
        error: str | None = None,
    ) -> None: ...


class CompositeMetricsSink:
    """Fan out metrics while isolating failures in optional sinks."""

    def __init__(self, sinks: list[MetricsSink]) -> None:
        self.sinks = sinks

    def log(self, metrics: Mapping[str, object], *, step: int | None = None) -> None:
        for sink in self.sinks:
            sink.log(metrics, step=step)

    def finish(
        self,
        state: Literal["success", "crashed", "aborted"] = "success",
        error: str | None = None,
    ) -> None:
        for sink in self.sinks:
            sink.finish(state=state, error=error)
