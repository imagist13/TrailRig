import sqlite3

import pytest

from trailrig.control.models import EpisodeJob
from trailrig.control.store import EpisodeStore, new_episode_id


def _job(experiment_id: str, sample_index: int) -> EpisodeJob:
    return EpisodeJob(
        episode_id=new_episode_id(),
        experiment_id=experiment_id,
        task_id="task",
        instruction="Do the task",
        group_id="task",
        sample_index=sample_index,
    )


def test_two_workers_claim_different_episodes(tmp_path) -> None:
    store = EpisodeStore(tmp_path / "control.sqlite3")
    store.register_worker("worker-1", 1)
    store.register_worker("worker-2", 1)
    jobs = [_job("experiment", 0), _job("experiment", 1)]
    store.submit(jobs)

    first = store.claim("worker-1", 1, 60)
    second = store.claim("worker-2", 1, 60)

    assert first is not None
    assert second is not None
    assert first.episode_id != second.episode_id
    assert {first.episode_id, second.episode_id} == {
        jobs[0].episode_id,
        jobs[1].episode_id,
    }
    assert store.experiment("experiment")["statuses"] == {"running": 2}


def test_worker_capacity_prevents_double_claim(tmp_path) -> None:
    store = EpisodeStore(tmp_path / "control.sqlite3")
    store.register_worker("worker-1", 1)
    jobs = [_job("experiment", 0), _job("experiment", 1)]
    store.submit(jobs)

    assert store.claim("worker-1", 1, 60) is not None
    assert store.claim("worker-1", 1, 60) is None


def test_completion_is_bound_to_lease_owner(tmp_path) -> None:
    store = EpisodeStore(tmp_path / "control.sqlite3")
    store.register_worker("worker-1", 1)
    job = _job("experiment", 0)
    store.submit([job])
    claimed = store.claim("worker-1", 1, 60)
    assert claimed is not None

    with pytest.raises(ValueError, match="leased"):
        store.complete(job.episode_id, "worker-2", "completed", {}, None)

    store.complete(job.episode_id, "worker-1", "completed", {"value": 1}, None)
    experiment = store.experiment("experiment")
    assert experiment["terminal"] is True
    assert experiment["workers"] == ["worker-1"]
    assert experiment["worker_counts"] == {"worker-1": 1}
    assert experiment["results"] == [{"value": 1}]


def test_expired_lease_can_be_claimed_by_another_worker(tmp_path) -> None:
    db_path = tmp_path / "control.sqlite3"
    store = EpisodeStore(db_path)
    store.register_worker("worker-1", 1)
    store.register_worker("worker-2", 1)
    job = _job("experiment", 0)
    store.submit([job])
    first = store.claim("worker-1", 1, 60)
    assert first is not None

    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "UPDATE episodes SET lease_until='2000-01-01T00:00:00+00:00' WHERE episode_id=?",
            (job.episode_id,),
        )

    second = store.claim("worker-2", 1, 60)
    assert second is not None
    assert second.episode_id == job.episode_id
