from __future__ import annotations

import json
from pathlib import Path

from trailrig.contracts import Completion, RewardResult, SamplingParams, Task
from trailrig.external.contracts import ExternalRolloutBatch, HarnessRun, summarize_harness_runs
from trailrig.gateway.contracts import (
    ChatCompletionRequest,
    GatewayCompletion,
    GatewayExchange,
)
from trailrig.storage import RunStore


def _exchange(index: int, prompt_ids: tuple[int, ...]) -> GatewayExchange:
    response_ids = (100 + index, 200 + index)
    return GatewayExchange(
        id=f"response-{index}",
        session_id="session",
        task_id="task",
        group_id="task",
        index=index,
        request=ChatCompletionRequest(
            model="model",
            messages=({"role": "user", "content": "task"},),
            sampling=SamplingParams(),
        ),
        response=GatewayCompletion(
            completion=Completion(
                text="answer",
                prompt_token_ids=prompt_ids,
                response_token_ids=response_ids,
                response_logprobs=(-0.1, -0.2),
            )
        ),
        started_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:00:01+00:00",
        latency_ms=1.0,
    )


def test_run_storage_uses_compact_canonical_jsonl_and_lightweight_index(tmp_path: Path) -> None:
    task = Task(id="task", instruction="solve")
    run = HarnessRun.create(
        task=task,
        group_id=task.id,
        sample_index=0,
        harness_name="harness",
        model_version="model",
        workspace=str(tmp_path / "workspace"),
        stdout_path=str(tmp_path / "stdout.log"),
        stderr_path=str(tmp_path / "stderr.log"),
    )
    exchanges = (
        _exchange(0, (1, 2, 3)),
        _exchange(1, (1, 2, 3, 100, 200, 4)),
    )
    run.finish(exit_code=0, timed_out=False, exchanges=exchanges)
    run.record_reward(RewardResult(total=1.0, components={"task": 1.0}, success=True))
    batch = ExternalRolloutBatch((run,), summarize_harness_runs((run,)))

    store = RunStore(tmp_path / "run")
    store.write_external_rollout(batch)

    payload = json.loads((store.run_dir / "harness_runs.jsonl").read_text(encoding="utf-8"))
    assert payload["format"] == "trailrig-run-compact-v1"
    second_completion = payload["exchanges"][1]["response"]["completion"]
    assert second_completion["prompt_common_prefix"] == 3
    assert second_completion["prompt_token_suffix"] == [100, 200, 4]
    assert "prompt_token_ids" not in second_completion

    restored = HarnessRun.from_dict(payload)
    assert restored.exchanges[1].response.completion.prompt_token_ids == (1, 2, 3, 100, 200, 4)
    assert restored.to_dict() == run.to_dict()

    index = json.loads((store.run_dir / "harness_runs" / "index.json").read_text())
    assert index["format"] == "trailrig-run-index-v1"
    assert index["runs"][0]["id"] == run.id
    assert index["runs"][0]["model_calls"] == 2
    assert "exchanges" not in index["runs"][0]
    assert not (store.run_dir / "harness_runs" / f"{run.id}.json").exists()
