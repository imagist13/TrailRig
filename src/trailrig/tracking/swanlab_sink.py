"""Optional SwanLab metrics backend."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)


class SwanLabMetricsSink:
    """Mirror TrailRig metrics into a SwanLab run."""

    def __init__(
        self,
        *,
        project: str,
        name: str,
        config: Mapping[str, Any],
        mode: str = "local",
        log_dir: str | Path = "swanlog",
        group: str | None = None,
        tags: list[str] | None = None,
        sdk: Any | None = None,
        fail_open: bool = True,
    ) -> None:
        self.fail_open = fail_open
        self.disabled = False
        try:
            os.environ.setdefault("PYTHONIOENCODING", "utf-8")
            for stream in (sys.stdout, sys.stderr):
                if hasattr(stream, "reconfigure"):
                    try:
                        stream.reconfigure(encoding="utf-8", errors="backslashreplace")
                    except (AttributeError, OSError):
                        pass
            if sdk is None:
                import swanlab
                from swanlab import Settings

                self.sdk = swanlab
                init_settings = Settings(interactive=False)
            else:
                self.sdk = sdk
                init_settings = None
            kwargs: dict[str, Any] = {}
            if init_settings is not None:
                kwargs["settings"] = init_settings
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.sdk.init(
                    project=project,
                    name=name,
                    mode=mode,
                    log_dir=str(log_dir),
                    group=group,
                    tags=tags or [],
                    config=dict(config),
                    **kwargs,
                )
        except Exception as exc:
            if not fail_open:
                raise
            logger.warning("SwanLab disabled after initialization failure: %s", exc)
            self.sdk = None
            self.disabled = True

    def log(self, metrics: Mapping[str, object], *, step: int | None = None) -> None:
        if self.disabled or self.sdk is None:
            return
        chart_metrics = {
            key: value for key, value in metrics.items() if isinstance(value, (int, float, bool))
        }
        if not chart_metrics:
            return
        try:
            self.sdk.log(chart_metrics, step=step)
        except Exception as exc:
            if not self.fail_open:
                raise
            logger.warning("SwanLab log failed; disabling tracking: %s", exc)
            self.disabled = True

    def finish(
        self,
        state: Literal["success", "crashed", "aborted"] = "success",
        error: str | None = None,
    ) -> None:
        if self.disabled or self.sdk is None:
            return
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.sdk.finish(state=state, error=error)
        except Exception as exc:
            if not self.fail_open:
                raise
            logger.warning("SwanLab finish failed: %s", exc)
        finally:
            self.disabled = True
