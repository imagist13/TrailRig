"""Protocol implemented by episode-level reward functions."""

from __future__ import annotations

from typing import Protocol

from trailrig.contracts import Episode, RewardResult, Task


class Reward(Protocol):
    """Score a completed trajectory."""

    def score(self, task: Task, episode: Episode) -> RewardResult: ...
