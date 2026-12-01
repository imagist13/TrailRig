"""Convert external harness exchanges into GRPO training samples."""

from __future__ import annotations

from collections import defaultdict

from trailrig.external.contracts import ExternalRolloutBatch, HarnessRun
from trailrig.trainers.grpo import (
    TokenTrainingExample,
    TrainingBatch,
    group_advantages,
)


class HarnessGRPOTrainer:
    """Normalize valid harness runs and retain model-generated spans only."""

    def __init__(
        self,
        *,
        normalize_std: bool = True,
        advantage_epsilon: float = 1e-6,
    ) -> None:
        self.normalize_std = normalize_std
        self.advantage_epsilon = advantage_epsilon

    def prepare(self, rollout: ExternalRolloutBatch) -> TrainingBatch:
        eligible = [run for run in rollout.runs if run.eligible_for_training]
        grouped: dict[str, list[HarnessRun]] = defaultdict(list)
        for run in eligible:
            grouped[run.group_id].append(run)

        group_means: dict[str, float] = {}
        advantages_by_run: dict[str, float] = {}
        for group_id, runs in grouped.items():
            rewards = [run.total_reward for run in runs]
            group_means[group_id] = sum(rewards) / len(rewards)
            advantages = group_advantages(
                rewards,
                normalize_std=self.normalize_std,
                epsilon=self.advantage_epsilon,
            )
            for run, advantage in zip(runs, advantages, strict=True):
                advantages_by_run[run.id] = advantage

        examples: list[TokenTrainingExample] = []
        sequence_modes: dict[str, int] = defaultdict(int)
        for run in eligible:
            advantage = advantages_by_run[run.id]
            continuous = self._continuous_example(run, advantage)
            if continuous is not None:
                examples.append(continuous)
                sequence_modes["continuous_episode"] += 1
                continue
            sequence_modes["per_model_call"] += 1
            for exchange in run.exchanges:
                completion = exchange.response.completion
                response_ids = completion.response_token_ids
                if not response_ids:
                    continue
                prompt_ids = completion.prompt_token_ids
                logprobs = completion.response_logprobs
                if not logprobs:
                    logprobs = tuple(0.0 for _ in response_ids)
                old_logprobs_by_token = (0.0,) * len(prompt_ids) + logprobs
                loss_mask = (0,) * len(prompt_ids) + (1,) * len(response_ids)
                action = (
                    exchange.response.tool_calls[0].name if exchange.response.tool_calls else "chat"
                )
                examples.append(
                    TokenTrainingExample(
                        group_id=run.group_id,
                        episode_id=run.id,
                        turn_index=exchange.index,
                        sequence_ids=prompt_ids + response_ids,
                        old_logprobs=old_logprobs_by_token,
                        loss_mask=loss_mask,
                        advantage=advantage,
                        reward=run.total_reward,
                        metadata={
                            "task_id": run.task.id,
                            "harness": run.harness_name,
                            "action": action,
                            "success": run.success,
                        },
                    )
                )
        return TrainingBatch(
            examples=tuple(examples),
            group_reward_means=group_means,
            metadata={
                "algorithm": "grpo",
                "groups": len(grouped),
                "eligible_runs": len(eligible),
                "excluded_runs": len(rollout.runs) - len(eligible),
                "sequence_modes": dict(sequence_modes),
            },
        )

    @staticmethod
    def _continuous_example(
        run: object,
        advantage: float,
    ) -> TokenTrainingExample | None:
        full_tokens: list[int] = []
        old_logprobs: list[float] = []
        loss_mask: list[int] = []
        for exchange in run.exchanges:
            completion = exchange.response.completion
            prompt_ids = list(completion.prompt_token_ids)
            response_ids = list(completion.response_token_ids)
            if not prompt_ids or not response_ids:
                return None
            if not full_tokens:
                prompt_delta = prompt_ids
            elif prompt_ids[: len(full_tokens)] == full_tokens:
                prompt_delta = prompt_ids[len(full_tokens) :]
            else:
                return None
            full_tokens.extend(prompt_delta)
            old_logprobs.extend([0.0] * len(prompt_delta))
            loss_mask.extend([0] * len(prompt_delta))
            if len(completion.response_logprobs) != len(response_ids):
                return None
            full_tokens.extend(response_ids)
            old_logprobs.extend(completion.response_logprobs)
            loss_mask.extend([1] * len(response_ids))
        if not full_tokens or not any(loss_mask):
            return None
        return TokenTrainingExample(
            group_id=run.group_id,
            episode_id=run.id,
            turn_index=0,
            sequence_ids=tuple(full_tokens),
            old_logprobs=tuple(old_logprobs),
            loss_mask=tuple(loss_mask),
            advantage=advantage,
            reward=run.total_reward,
            metadata={
                "task_id": run.task.id,
                "harness": run.harness_name,
                "success": run.success,
                "sequence_mode": "continuous_episode",
                "model_calls": len(run.exchanges),
            },
        )
