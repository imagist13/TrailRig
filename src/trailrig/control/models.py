"""Control-plane request and response models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class WorkerRegistration(BaseModel):
    worker_id: str
    capacity: int = Field(default=1, ge=1)


class WorkerHeartbeat(BaseModel):
    worker_id: str
    capacity: int = Field(default=1, ge=1)


class WorkerClaimRequest(BaseModel):
    worker_id: str
    capacity: int = Field(default=1, ge=1)
    lease_seconds: int = Field(default=300, ge=10)


class EpisodeJob(BaseModel):
    episode_id: str
    experiment_id: str
    task_id: str
    instruction: str
    payload: dict[str, Any] = Field(default_factory=dict)
    task_metadata: dict[str, Any] = Field(default_factory=dict)
    group_id: str
    sample_index: int = Field(ge=0)


class ExperimentSubmission(BaseModel):
    episodes: list[EpisodeJob]


class EpisodeCompletion(BaseModel):
    status: Literal["completed", "failed"]
    result: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class EpisodeRecord(BaseModel):
    episode_id: str
    experiment_id: str
    status: str
    worker_id: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
