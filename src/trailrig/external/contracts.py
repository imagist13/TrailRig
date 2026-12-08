"""Contracts for running an unchanged external harness."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from trailrig.contracts import RewardRecording, Task, to_jsonable, utc_now
from trailrig.errors import ConfigurationError
from trailrig.gateway.contracts import GatewayExchange

MAX_TURNS_ENV = "TRAILRIG_MAX_TURNS"
RUN_STORAGE_FORMAT = "trailrig-run-compact-v1"
RUN_INDEX_FORMAT = "trailrig-run-index-v1"


def _common_prefix_length(left: Sequence[int], right: Sequence[int]) -> int:
    length = min(len(left), len(right))
    for index in range(length):
        if left[index] != right[index]:
            return index
    return length


def _expand_compact_run(payload: Mapping[str, object]) -> Mapping[str, object]:
    """Restore full prompt token arrays from the delta-encoded storage form."""
    if payload.get("format") != RUN_STORAGE_FORMAT:
        return payload
    raw_exchanges = payload.get("exchanges", [])
    if not isinstance(raw_exchanges, list):
        raise ValueError("compact run exchanges must be a list")
    expanded: list[dict[str, object]] = []
    previous_prompt: tuple[int, ...] = ()
    for raw_exchange in raw_exchanges:
        if not isinstance(raw_exchange, Mapping):
            raise ValueError("compact run exchange must be an object")
        exchange = dict(raw_exchange)
        raw_response = exchange.get("response")
        if not isinstance(raw_response, Mapping):
            raise ValueError("compact exchange response must be an object")
        response = dict(raw_response)
        raw_completion = response.get("completion")
        if not isinstance(raw_completion, Mapping):
            raise ValueError("compact exchange completion must be an object")
        completion = dict(raw_completion)
        if "prompt_token_suffix" in completion:
            common = completion.pop("prompt_common_prefix", 0)
            suffix = completion.pop("prompt_token_suffix")
            if (
                isinstance(common, bool)
                or not isinstance(common, int)
                or common < 0
                or common > len(previous_prompt)
                or not isinstance(suffix, list)
            ):
                raise ValueError("invalid compact prompt delta")
            prompt = previous_prompt[:common] + tuple(int(token) for token in suffix)
            completion["prompt_token_ids"] = list(prompt)
            previous_prompt = prompt
        response["completion"] = completion
        exchange["response"] = response
        expanded.append(exchange)
    result = dict(payload)
    result["exchanges"] = expanded
    return result


@dataclass(frozen=True, slots=True)
class HarnessSpec:
    """Launch configuration for a local external harness process."""

    name: str
    command: tuple[str, ...]
    result_file: str = "trailrig_result.json"
    timeout_seconds: float = 300.0
    env: Mapping[str, str] = field(default_factory=dict)
    container_image: str | None = None
    recipe: str | None = None
    network: str = "host"

    @property
    def max_turns(self) -> int | None:
        """Per-session model call limit taken from ``TRAILRIG_MAX_TURNS``."""
        raw = self.env.get(MAX_TURNS_ENV)
        if raw is None or not str(raw).strip():
            return None
        try:
            value = int(str(raw))
        except ValueError as exc:
            raise ConfigurationError(
                f"harness env {MAX_TURNS_ENV} must be a positive integer, got {raw!r}"
            ) from exc
        if value < 1:
            raise ConfigurationError(
                f"harness env {MAX_TURNS_ENV} must be a positive integer, got {raw!r}"
            )
        return value


@dataclass(slots=True)
class HarnessRun(RewardRecording):
    """One external-harness execution and all model calls it made."""

    id: str
    task: Task
    group_id: str
    sample_index: int
    harness_name: str
    model_version: str
    exchanges: tuple[GatewayExchange, ...]
    workspace: str
    stdout_path: str
    stderr_path: str
    exit_code: int | None
    timed_out: bool
    started_at: str
    finished_at: str | None = None
    error: str | None = None
    result: Mapping[str, object] = field(default_factory=dict)
    total_reward: float = 0.0
    reward_components: Mapping[str, float] = field(default_factory=dict)
    success: bool = False
    metadata: Mapping[str, object] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        task: Task,
        group_id: str,
        sample_index: int,
        harness_name: str,
        model_version: str,
        workspace: str,
        stdout_path: str,
        stderr_path: str,
    ) -> HarnessRun:
        return cls(
            id=uuid.uuid4().hex,
            task=task,
            group_id=group_id,
            sample_index=sample_index,
            harness_name=harness_name,
            model_version=model_version,
            exchanges=(),
            workspace=workspace,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            exit_code=None,
            timed_out=False,
            started_at=utc_now(),
        )

    @property
    def process_completed(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and self.error is None

    @property
    def eligible_for_training(self) -> bool:
        turn_limited = (
            self.metadata.get("limited") is True
            and self.exit_code is not None
            and not self.timed_out
        )
        return (
            (self.process_completed or turn_limited)
            and bool(self.exchanges)
            and any(exchange.response.completion.response_token_ids for exchange in self.exchanges)
        )

    def finish(
        self,
        *,
        exit_code: int | None,
        timed_out: bool,
        exchanges: Sequence[GatewayExchange],
        error: str | None = None,
        result: Mapping[str, object] | None = None,
    ) -> None:
        self.exit_code = exit_code
        self.timed_out = timed_out
        self.exchanges = tuple(exchanges)
        self.error = error
        self.result = dict(result or {})
        self.finished_at = utc_now()

    def to_dict(self) -> dict[str, object]:
        return dict(to_jsonable(self))

    def to_compact_dict(self) -> dict[str, object]:
        """Serialize exchanges with prompt token deltas instead of repeated prefixes."""
        payload = self.to_dict()
        encoded_exchanges: list[dict[str, object]] = []
        previous_prompt: tuple[int, ...] = ()
        for exchange in self.exchanges:
            exchange_payload = dict(to_jsonable(exchange))
            raw_response = exchange_payload.get("response")
            if not isinstance(raw_response, Mapping):
                raise ValueError("exchange response must be an object")
            response = dict(raw_response)
            raw_completion = response.get("completion")
            if not isinstance(raw_completion, Mapping):
                raise ValueError("exchange completion must be an object")
            completion = dict(raw_completion)
            prompt = tuple(int(token) for token in completion.pop("prompt_token_ids", ()))
            common = _common_prefix_length(previous_prompt, prompt)
            completion["prompt_common_prefix"] = common
            completion["prompt_token_suffix"] = list(prompt[common:])
            response["completion"] = completion
            exchange_payload["response"] = response
            encoded_exchanges.append(exchange_payload)
            previous_prompt = prompt
        payload["format"] = RUN_STORAGE_FORMAT
        payload["exchanges"] = encoded_exchanges
        return payload

    def to_index_dict(self) -> dict[str, object]:
        """Return the small lookup record written beside the canonical JSONL."""
        return {
            "id": self.id,
            "task_id": self.task.id,
            "group_id": self.group_id,
            "sample_index": self.sample_index,
            "harness_name": self.harness_name,
            "model_version": self.model_version,
            "success": self.success,
            "total_reward": self.total_reward,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "error": self.error,
            "model_calls": len(self.exchanges),
            "response_tokens": sum(
                len(exchange.response.completion.response_token_ids) for exchange in self.exchanges
            ),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> HarnessRun:
        payload = _expand_compact_run(payload)
        task_payload = payload["task"]
        if not isinstance(task_payload, Mapping):
            raise ValueError("run task must be an object")
        exchange_payloads = payload.get("exchanges", [])
        return cls(
            id=str(payload["id"]),
            task=Task(
                id=str(task_payload["id"]),
                instruction=str(task_payload["instruction"]),
                payload=dict(task_payload.get("payload", {})),
                metadata=dict(task_payload.get("metadata", {})),
                seed=task_payload.get("seed"),
            ),
            group_id=str(payload["group_id"]),
            sample_index=int(payload["sample_index"]),
            harness_name=str(payload["harness_name"]),
            model_version=str(payload["model_version"]),
            exchanges=tuple(
                GatewayExchange.from_dict(exchange)
                for exchange in exchange_payloads
                if isinstance(exchange, Mapping)
            ),
            workspace=str(payload["workspace"]),
            stdout_path=str(payload["stdout_path"]),
            stderr_path=str(payload["stderr_path"]),
            exit_code=payload.get("exit_code"),
            timed_out=bool(payload.get("timed_out", False)),
            started_at=str(payload["started_at"]),
            finished_at=(
                str(payload["finished_at"]) if payload.get("finished_at") is not None else None
            ),
            error=str(payload["error"]) if payload.get("error") is not None else None,
            result=dict(payload.get("result", {})),
            total_reward=float(payload.get("total_reward", 0.0)),
            reward_components=dict(payload.get("reward_components", {})),
            success=bool(payload.get("success", False)),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(frozen=True, slots=True)
class ExternalRolloutBatch:
    runs: tuple[HarnessRun, ...]
    summary: dict[str, object]


def summarize_harness_runs(runs: Sequence[HarnessRun]) -> dict[str, object]:
    if not runs:
        return {
            "runs": 0,
            "tasks": 0,
            "training_eligible": 0,
            "success_rate": 0.0,
            "mean_reward": 0.0,
            "model_calls": 0,
            "response_tokens": 0,
            "errors": {},
        }
    errors: dict[str, int] = {}
    for run in runs:
        if run.error:
            errors[run.error] = errors.get(run.error, 0) + 1
        elif run.timed_out:
            errors["timeout"] = errors.get("timeout", 0) + 1
        elif run.exit_code not in (0, None):
            key = f"exit_code_{run.exit_code}"
            errors[key] = errors.get(key, 0) + 1
    total_model_calls = sum(len(run.exchanges) for run in runs)
    total_response_tokens = sum(
        len(exchange.response.completion.response_token_ids)
        for run in runs
        for exchange in run.exchanges
    )
    total_tool_calls = sum(
        len(exchange.response.tool_calls) for run in runs for exchange in run.exchanges
    )
    return {
        "runs": len(runs),
        "tasks": len({run.task.id for run in runs}),
        "training_eligible": sum(run.eligible_for_training for run in runs),
        "success_rate": sum(run.success for run in runs) / len(runs),
        "mean_reward": sum(run.total_reward for run in runs) / len(runs),
        "model_calls": total_model_calls,
        "tool_calls": total_tool_calls,
        "response_tokens": total_response_tokens,
        "mean_model_calls": total_model_calls / len(runs),
        "mean_tool_calls": total_tool_calls / len(runs),
        "mean_response_tokens": total_response_tokens / len(runs),
        "errors": errors,
    }


class ExternalHarnessEngine:
    """Run grouped task attempts through a local external harness."""

    def __init__(self, runner: object, reward: object) -> None:
        self.runner = runner
        self.reward = reward

    def collect(self, tasks: Sequence[Task], group_size: int) -> ExternalRolloutBatch:
        if group_size < 1:
            raise ValueError("group_size must be positive")
        runs: list[HarnessRun] = []
        for task in tasks:
            for sample_index in range(group_size):
                run = self.runner.run(
                    task,
                    group_id=task.id,
                    sample_index=sample_index,
                )
                reward = self.reward.score(task, run)
                run.record_reward(reward)
                runs.append(run)
        return ExternalRolloutBatch(tuple(runs), summarize_harness_runs(runs))
