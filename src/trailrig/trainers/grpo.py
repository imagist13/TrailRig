"""Backend-neutral GRPO preparation and a dry-run optimizer."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from trailrig.contracts import Episode, to_jsonable
from trailrig.rollouts.engine import RolloutBatch


@dataclass(frozen=True, slots=True)
class TokenTrainingExample:
    """One token-aligned trajectory ready for a policy optimizer.

    ``old_logprobs`` and ``loss_mask`` have the same length as
    ``sequence_ids``. Environment and prompt positions have zero logprob and
    zero mask; assistant-generated positions have their sampling logprob and
    mask one.
    """

    group_id: str
    episode_id: str
    turn_index: int
    sequence_ids: tuple[int, ...]
    old_logprobs: tuple[float, ...]
    loss_mask: tuple[int, ...]
    advantage: float
    reward: float
    metadata: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    examples: tuple[TokenTrainingExample, ...]
    group_reward_means: Mapping[str, float]
    metadata: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class UpdateStats:
    examples: int
    tokens: int
    mean_advantage: float
    max_abs_advantage: float
    objective_proxy: float
    optimizer: str

    def to_dict(self) -> dict[str, object]:
        return dict(to_jsonable(self))


class PolicyOptimizer(Protocol):
    """Adapter around an actual policy optimizer such as TRL or verl."""

    def update(self, batch: TrainingBatch) -> UpdateStats: ...


def group_advantages(
    rewards: Sequence[float],
    *,
    normalize_std: bool = True,
    epsilon: float = 1e-6,
) -> list[float]:
    """Compute GRPO advantages for the rewards of one rollout group.

    Degenerate groups (standard deviation at or below ``epsilon``) carry no
    learning signal and yield all-zero advantages.
    """
    mean = sum(rewards) / len(rewards)
    variance = sum((reward - mean) ** 2 for reward in rewards) / len(rewards)
    std = math.sqrt(variance)
    if std <= epsilon:
        return [0.0] * len(rewards)
    if not normalize_std:
        return list(rewards)
    return [(reward - mean) / (std + epsilon) for reward in rewards]


class GRPOTrainer:
    """Normalize rewards per group and prepare token-level policy updates."""

    def __init__(
        self,
        optimizer: PolicyOptimizer,
        normalize_std: bool = True,
        advantage_epsilon: float = 1e-6,
    ) -> None:
        self.optimizer = optimizer
        self.normalize_std = normalize_std
        self.advantage_epsilon = advantage_epsilon

    def prepare(self, rollout: RolloutBatch) -> TrainingBatch:
        grouped: dict[str, list[Episode]] = defaultdict(list)
        for episode in rollout.episodes:
            grouped[episode.group_id].append(episode)

        group_reward_means: dict[str, float] = {}
        advantages_by_episode: dict[str, float] = {}
        for group_id, episodes in grouped.items():
            rewards = [episode.total_reward for episode in episodes]
            group_reward_means[group_id] = sum(rewards) / len(rewards)
            advantages = group_advantages(
                rewards,
                normalize_std=self.normalize_std,
                epsilon=self.advantage_epsilon,
            )
            for episode, advantage in zip(episodes, advantages, strict=True):
                advantages_by_episode[episode.id] = advantage

        examples: list[TokenTrainingExample] = []
        for episode in rollout.episodes:
            advantage = advantages_by_episode[episode.id]
            for turn in episode.turns:
                response_ids = turn.completion.response_token_ids
                if not response_ids:
                    continue
                prompt_ids = turn.completion.prompt_token_ids
                logprobs = turn.completion.response_logprobs
                if not logprobs:
                    logprobs = tuple(0.0 for _ in response_ids)
                old_logprobs_by_token = (0.0,) * len(prompt_ids) + logprobs
                loss_mask = (0,) * len(prompt_ids) + (1,) * len(response_ids)
                examples.append(
                    TokenTrainingExample(
                        group_id=episode.group_id,
                        episode_id=episode.id,
                        turn_index=turn.index,
                        sequence_ids=prompt_ids + response_ids,
                        old_logprobs=old_logprobs_by_token,
                        loss_mask=loss_mask,
                        advantage=advantage,
                        reward=episode.total_reward,
                        metadata={
                            "task_id": episode.task.id,
                            "action": turn.action.name,
                            "success": episode.success,
                        },
                    )
                )
        return TrainingBatch(
            examples=tuple(examples),
            group_reward_means=group_reward_means,
            metadata={"algorithm": "grpo", "groups": len(grouped)},
        )

    def update(self, rollout: RolloutBatch) -> UpdateStats:
        return self.optimizer.update(self.prepare(rollout))


class DryRunOptimizer:
    """Validate and summarize a training batch without updating model weights."""

    name = "dry-run"

    def __init__(self) -> None:
        self.last_batch: TrainingBatch | None = None

    def update(self, batch: TrainingBatch) -> UpdateStats:
        self.last_batch = batch
        tokens = sum(sum(example.loss_mask) for example in batch.examples)
        advantages = [example.advantage for example in batch.examples]
        weighted_logprobs = sum(
            sum(example.advantage * logprob for logprob in example.old_logprobs)
            for example in batch.examples
        )
        return UpdateStats(
            examples=len(batch.examples),
            tokens=tokens,
            mean_advantage=(sum(advantages) / len(advantages) if advantages else 0.0),
            max_abs_advantage=max((abs(value) for value in advantages), default=0.0),
            objective_proxy=weighted_logprobs / tokens if tokens else 0.0,
            optimizer=self.name,
        )
