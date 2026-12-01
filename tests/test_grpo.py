import copy

from trailrig.actors.json_action import JsonActionParser
from trailrig.actors.scripted import ScriptedCounterActor
from trailrig.contracts import SamplingParams, Task
from trailrig.harness.counter import CounterHarness
from trailrig.rewards.counter import CounterReward
from trailrig.rollouts.engine import RolloutBatch, RolloutEngine, summarize_episodes
from trailrig.trainers.grpo import DryRunOptimizer, GRPOTrainer


def _collect_one_episode():
    task = Task("one", "Start at 1. Add 4.", {"start": 1, "delta": 4})
    engine = RolloutEngine(
        ScriptedCounterActor(),
        CounterHarness,
        JsonActionParser(),
        CounterReward(),
        max_steps=4,
    )
    return engine.collect([task], group_size=1, sampling=SamplingParams()).episodes[0]


def test_grpo_normalizes_rewards_within_group() -> None:
    successful = _collect_one_episode()
    failed = copy.deepcopy(successful)
    failed.id = "failed"
    failed.success = False
    successful.id = "successful"
    successful.total_reward = 1.0
    failed.total_reward = 0.0

    episodes = (successful, failed)
    batch = RolloutBatch(episodes, summarize_episodes(episodes))
    trainer = GRPOTrainer(DryRunOptimizer())

    prepared = trainer.prepare(batch)

    assert prepared.group_reward_means[successful.group_id] == 0.5
    advantages = {round(example.advantage, 4) for example in prepared.examples}
    assert advantages == {-1.0, 1.0}
    assert all(set(example.loss_mask) == {0, 1} for example in prepared.examples)


def test_dry_run_optimizer_reports_token_statistics() -> None:
    episode = _collect_one_episode()
    batch = RolloutBatch((episode,), summarize_episodes((episode,)))
    optimizer = DryRunOptimizer()
    stats = GRPOTrainer(optimizer).update(batch)

    assert stats.examples == 2
    assert stats.tokens > 0
    assert stats.mean_advantage == 0.0
    assert stats.max_abs_advantage == 0.0
    assert optimizer.last_batch is not None


def test_mixed_group_contains_nonzero_learning_signal() -> None:
    task = Task("one", "Start at 1. Add 4.", {"start": 1, "delta": 4})
    engine = RolloutEngine(
        ScriptedCounterActor(error_every=2),
        CounterHarness,
        JsonActionParser(),
        CounterReward(),
        max_steps=4,
    )
    rollout = engine.collect([task], group_size=2, sampling=SamplingParams())

    stats = GRPOTrainer(DryRunOptimizer()).update(rollout)

    assert rollout.summary["success_rate"] == 0.5
    assert stats.max_abs_advantage > 0.99
