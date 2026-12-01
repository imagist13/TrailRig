"""Always-on local metrics sink."""

from __future__ import annotations

from collections.abc import Mapping

from trailrig.storage import RunStore


class JsonlMetricsSink:
    def __init__(self, store: RunStore) -> None:
        self.store = store
        self.step = 0

    def log(self, metrics: Mapping[str, object], *, step: int | None = None) -> None:
        effective_step = self.step if step is None else step
        self.store.append_jsonl(
            "metrics.jsonl",
            ({"step": effective_step, **dict(metrics)},),
        )
        self.step = effective_step + 1

    def finish(
        self,
        state: str = "success",
        error: str | None = None,
    ) -> None:
        self.log({"run/state": state, "run/error": error or ""})
