"""TrailRig: a harness-first reinforcement learning framework for LLM agents."""

from trailrig.contracts import (
    Action,
    Completion,
    Episode,
    Message,
    Observation,
    Prompt,
    RewardResult,
    SamplingParams,
    StepResult,
    Task,
    Turn,
)

__all__ = [
    "Action",
    "Completion",
    "Episode",
    "Message",
    "Observation",
    "Prompt",
    "RewardResult",
    "SamplingParams",
    "StepResult",
    "Task",
    "Turn",
]

__version__ = "0.5.0"
