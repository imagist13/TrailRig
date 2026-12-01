"""Protocols implemented by policies and action parsers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from trailrig.contracts import Action, Completion, Prompt, SamplingParams


class Actor(Protocol):
    """A batched policy interface.

    The interface is intentionally batch-oriented so local, HTTP, vLLM, and
    distributed actors can share the same rollout engine.
    """

    @property
    def model_version(self) -> str: ...

    def generate(
        self,
        prompts: Sequence[Prompt],
        sampling: SamplingParams,
    ) -> Sequence[Completion]: ...


class ActionParser(Protocol):
    """Convert free-form model output into a structured action."""

    def parse(self, completion: Completion) -> Action: ...
