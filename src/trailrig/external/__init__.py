"""External harness execution and trajectory training."""

from trailrig.external.contracts import (
    ExternalHarnessEngine,
    ExternalRolloutBatch,
    HarnessRun,
    HarnessSpec,
)
from trailrig.external.rewards import ExternalCounterReward
from trailrig.external.runner import LocalHarnessRunner
from trailrig.external.trainer import HarnessGRPOTrainer

__all__ = [
    "ExternalCounterReward",
    "ExternalHarnessEngine",
    "ExternalRolloutBatch",
    "HarnessGRPOTrainer",
    "HarnessRun",
    "HarnessSpec",
    "LocalHarnessRunner",
]
