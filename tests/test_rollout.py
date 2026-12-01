from trailrig.actors.json_action import JsonActionParser
from trailrig.actors.scripted import ScriptedCounterActor
from trailrig.contracts import SamplingParams, Task
from trailrig.harness.counter import CounterHarness
from trailrig.rewards.counter import CounterReward
from trailrig.rollouts.engine import RolloutEngine
from trailrig.storage import RunStore


def test_rollout_collects_grouped_successful_episodes(tmp_path) -> None:
    tasks = [
        Task("one", "Start at 1. Add 4.", {"start": 1, "delta": 4}),
        Task("two", "Start at -3. Add 8.", {"start": -3, "delta": 8}),
    ]
    engine = RolloutEngine(
        ScriptedCounterActor(),
        CounterHarness,
        JsonActionParser(),
        CounterReward(),
        max_steps=4,
    )

    batch = engine.collect(tasks, group_size=2, sampling=SamplingParams())

    assert len(batch.episodes) == 4
    assert batch.summary["success_rate"] == 1.0
    assert batch.summary["mean_turns"] == 2.0
    assert all(episode.terminal for episode in batch.episodes)
    assert all(len(episode.turns) == 2 for episode in batch.episodes)
    assert {episode.group_id for episode in batch.episodes} == {"one", "two"}
    assert [episode.metadata["sample_index"] for episode in batch.episodes] == [0, 1, 0, 1]

    store = RunStore.create(tmp_path / "runs", "test-run")
    store.write_rollout(batch)
    assert (store.run_dir / "episodes.jsonl").read_text(encoding="utf-8").count("\n") == 4
    assert "success_rate" in (store.run_dir / "summary.json").read_text(encoding="utf-8")
