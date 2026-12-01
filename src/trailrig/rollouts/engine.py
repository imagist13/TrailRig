"""Episode execution and grouped trajectory collection."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from trailrig.actors.base import ActionParser, Actor
from trailrig.contracts import (
    Action,
    Episode,
    Message,
    Observation,
    Prompt,
    RewardResult,
    SamplingParams,
    StepResult,
    Task,
    ToolResult,
    Turn,
    to_jsonable,
    utc_now,
)
from trailrig.errors import ActionParseError
from trailrig.harness.base import Harness
from trailrig.rewards.base import Reward

DEFAULT_SYSTEM_PROMPT = """You are an agent operating through tools.
Reply with exactly one JSON object in this form:
{"tool": "<tool_name>", "arguments": {...}}
Do not include prose outside the JSON object."""


@dataclass(frozen=True, slots=True)
class RolloutBatch:
    """Episodes sampled for a set of tasks and their aggregate metrics."""

    episodes: tuple[Episode, ...]
    summary: dict[str, object]


def summarize_episodes(episodes: Sequence[Episode]) -> dict[str, object]:
    if not episodes:
        return {
            "episodes": 0,
            "tasks": 0,
            "success_rate": 0.0,
            "mean_reward": 0.0,
            "mean_turns": 0.0,
            "total_response_tokens": 0,
            "exit_reasons": {},
        }
    exit_reasons: dict[str, int] = {}
    for episode in episodes:
        exit_reasons[episode.exit_reason] = exit_reasons.get(episode.exit_reason, 0) + 1
    total_turns = sum(len(episode.turns) for episode in episodes)
    total_tokens = sum(
        len(turn.completion.response_token_ids) for episode in episodes for turn in episode.turns
    )
    return {
        "episodes": len(episodes),
        "tasks": len({episode.task.id for episode in episodes}),
        "success_rate": sum(episode.success for episode in episodes) / len(episodes),
        "mean_reward": sum(episode.total_reward for episode in episodes) / len(episodes),
        "mean_turns": total_turns / len(episodes),
        "total_response_tokens": total_tokens,
        "exit_reasons": exit_reasons,
    }


class RolloutEngine:
    """Collect grouped trajectories through a stable Agent loop."""

    def __init__(
        self,
        actor: Actor,
        harness_factory: Callable[[], Harness],
        action_parser: ActionParser,
        reward: Reward,
        max_steps: int = 8,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.actor = actor
        self.harness_factory = harness_factory
        self.action_parser = action_parser
        self.reward = reward
        self.max_steps = max_steps
        self.system_prompt = system_prompt

    def collect(
        self,
        tasks: Sequence[Task],
        group_size: int,
        sampling: SamplingParams | None = None,
    ) -> RolloutBatch:
        if group_size < 1:
            raise ValueError("group_size must be positive")
        sampling = sampling or SamplingParams()
        episodes: list[Episode] = []
        for task in tasks:
            for sample_index in range(group_size):
                episodes.append(
                    self.run_episode(
                        task,
                        group_id=task.id,
                        sampling=sampling,
                        sample_index=sample_index,
                    )
                )
        return RolloutBatch(tuple(episodes), summarize_episodes(episodes))

    def run_episode(
        self,
        task: Task,
        group_id: str,
        sampling: SamplingParams,
        sample_index: int = 0,
    ) -> Episode:
        harness = self.harness_factory()
        episode = Episode(
            id=uuid.uuid4().hex,
            task=task,
            group_id=group_id,
            model_version=self.actor.model_version,
            harness_version=getattr(harness, "version", "unknown"),
            seed=sampling.seed,
            started_at=utc_now(),
            metadata={
                "sampling": to_jsonable(sampling),
                "sample_index": sample_index,
            },
        )
        messages: list[Message] = [
            Message("system", self.system_prompt),
            Message("user", task.instruction),
        ]

        try:
            initial = harness.reset(task)
            messages.append(Message("user", f"Environment: {initial.content}"))
            if initial.done:
                episode.finish("environment_done")
            else:
                episode.exit_reason = "max_steps"
                for step_index in range(self.max_steps):
                    started_at = utc_now()
                    prompt = Prompt(
                        tuple(messages),
                        task.id,
                        {
                            "step": step_index,
                            "group_id": group_id,
                            "episode_id": episode.id,
                            "sample_index": sample_index,
                        },
                    )
                    completion = self.actor.generate([prompt], sampling)[0]
                    try:
                        action = self.action_parser.parse(completion)
                    except ActionParseError as exc:
                        action = Action("__parse_error__", {}, raw_text=completion.text)
                        tool_result = ToolResult(
                            ok=False,
                            content=f"Invalid action: {exc}",
                            error="action_parse_error",
                        )
                        step = StepResult(
                            observation=Observation(tool_result.content),
                            tool_result=tool_result,
                        )
                    else:
                        step = harness.step(action)

                    messages.append(Message("assistant", completion.text))
                    messages.append(
                        Message(
                            "tool",
                            step.observation.content,
                            name=action.name,
                            metadata={"ok": step.tool_result.ok},
                        )
                    )
                    episode.turns.append(
                        Turn(
                            index=step_index,
                            prompt=prompt,
                            completion=completion,
                            action=action,
                            step=step,
                            started_at=started_at,
                            finished_at=utc_now(),
                        )
                    )
                    if step.done:
                        episode.finish("environment_done")
                        break
        except Exception as exc:
            episode.metadata = {
                **episode.metadata,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
            episode.finish("error")
        finally:
            try:
                harness.close()
            except Exception as exc:
                episode.metadata = {
                    **episode.metadata,
                    "close_error": {"type": type(exc).__name__, "message": str(exc)},
                }

        if not episode.terminal:
            episode.finish(episode.exit_reason)
        try:
            reward: RewardResult = self.reward.score(task, episode)
        except Exception as exc:
            reward = RewardResult(
                total=0.0,
                components={"reward_error": -1.0},
                success=False,
                metadata={"error": str(exc)},
            )
        episode.record_reward(reward)
        return episode


def episode_json(episode: Episode) -> str:
    """Serialize an episode as a compact JSON line."""
    return json.dumps(episode.to_dict(), ensure_ascii=False, separators=(",", ":"))
