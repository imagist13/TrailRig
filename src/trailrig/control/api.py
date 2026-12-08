"""FastAPI control plane for distributed episode execution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from trailrig import __version__
from trailrig.control.models import (
    EpisodeCompletion,
    ExperimentSubmission,
    WorkerClaimRequest,
    WorkerHeartbeat,
    WorkerRegistration,
)
from trailrig.control.store import EpisodeStore


def create_app(store_path: str | Path | None = None) -> FastAPI:
    path = Path(store_path or os.getenv("TRAILRIG_STORE", "runs/control.sqlite3")).resolve()
    store = EpisodeStore(path)
    app = FastAPI(title="TrailRig Control Plane", version=__version__)
    app.state.store = store

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/workers/register")
    def register_worker(body: WorkerRegistration) -> dict[str, Any]:
        store.register_worker(body.worker_id, body.capacity)
        return {"status": "registered", "worker_id": body.worker_id}

    @app.post("/v1/workers/heartbeat")
    def heartbeat(body: WorkerHeartbeat) -> dict[str, str]:
        store.heartbeat(body.worker_id, body.capacity)
        return {"status": "ok"}

    @app.get("/v1/workers")
    def workers() -> dict[str, Any]:
        return {"workers": store.list_workers()}

    @app.post("/v1/workers/{worker_id}/drain")
    def drain(worker_id: str) -> dict[str, str]:
        store.drain_worker(worker_id)
        return {"status": "draining", "worker_id": worker_id}

    @app.post("/v1/experiments/{experiment_id}/submit")
    def submit(experiment_id: str, body: ExperimentSubmission) -> dict[str, Any]:
        mismatched = [job.episode_id for job in body.episodes if job.experiment_id != experiment_id]
        if mismatched:
            raise HTTPException(
                status_code=400,
                detail="episode experiment_id does not match URL",
            )
        count = store.submit(body.episodes)
        return {"experiment_id": experiment_id, "submitted": count}

    @app.post("/v1/episodes/claim")
    def claim(body: WorkerClaimRequest) -> dict[str, Any]:
        job = store.claim(body.worker_id, body.capacity, body.lease_seconds)
        return {"job": job.model_dump() if job else None}

    @app.post("/v1/episodes/{episode_id}/complete")
    def complete(
        episode_id: str,
        worker_id: str,
        body: EpisodeCompletion,
    ) -> dict[str, str]:
        try:
            store.complete(
                episode_id,
                worker_id,
                body.status,
                body.result,
                body.error,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"status": body.status}

    @app.get("/v1/episodes/{episode_id}")
    def episode(episode_id: str) -> dict[str, Any]:
        try:
            return store.episode(episode_id).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="episode not found") from exc

    @app.get("/v1/experiments/{experiment_id}")
    def experiment(experiment_id: str) -> dict[str, Any]:
        return store.experiment(experiment_id)

    return app
