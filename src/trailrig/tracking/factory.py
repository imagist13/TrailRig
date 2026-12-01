"""Metrics sink construction and metric normalization."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from trailrig.storage import RunStore
from trailrig.tracking.base import CompositeMetricsSink
from trailrig.tracking.jsonl_sink import JsonlMetricsSink
from trailrig.tracking.swanlab_sink import SwanLabMetricsSink

logger = logging.getLogger(__name__)


def build_metrics_sink(
    store: RunStore,
    *,
    tracking: Mapping[str, Any] | None,
    run_config: Mapping[str, Any],
) -> CompositeMetricsSink:
    sinks: list[Any] = [JsonlMetricsSink(store)]
    if tracking and tracking.get("kind", "swanlab") == "swanlab":
        sinks.append(
            SwanLabMetricsSink(
                project=str(tracking.get("project", "TrailRig")),
                name=str(tracking.get("name", store.run_dir.name)),
                mode=str(tracking.get("mode", "offline")),
                log_dir=tracking.get("log_dir", store.run_dir / "swanlog"),
                group=(str(tracking["group"]) if tracking.get("group") is not None else None),
                tags=[str(tag) for tag in tracking.get("tags", [])],
                config=run_config,
                fail_open=bool(tracking.get("fail_open", True)),
            )
        )
    elif tracking:
        logger.warning("unknown tracking backend %r", tracking.get("kind"))
    return CompositeMetricsSink(sinks)


def prefixed(prefix: str, values: Mapping[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in values.items():
        name = f"{prefix}/{key}"
        if isinstance(value, Mapping):
            result.update(prefixed(name, value))
        elif isinstance(value, (int, float, str, bool)) or value is None:
            result[name] = value
    return result
