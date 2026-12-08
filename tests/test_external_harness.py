import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from trailrig.contracts import Completion, Task
from trailrig.errors import ConfigurationError
from trailrig.external.contracts import ExternalRolloutBatch, HarnessSpec, summarize_harness_runs
from trailrig.external.rewards import ExternalCounterReward
from trailrig.external.runner import LocalHarnessRunner
from trailrig.external.trainer import HarnessGRPOTrainer
from trailrig.gateway.backends import ScriptedCounterBackend, parse_tool_calls
from trailrig.gateway.server import ModelGateway

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HARNESS_SCRIPT = PROJECT_ROOT / "examples" / "external_counter_harness.py"


def _spec() -> HarnessSpec:
    return HarnessSpec(
        name="counter-python-test",
        command=(sys.executable, str(HARNESS_SCRIPT)),
        timeout_seconds=30,
        env={"TRAILRIG_MAX_TURNS": "4"},
    )


def test_external_harness_runs_unchanged_through_gateway(tmp_path) -> None:
    task = Task(
        "counter",
        "Start at 1. Add 4. Use the tools, then submit.",
        {"start": 1, "delta": 4},
    )
    with ModelGateway(ScriptedCounterBackend()) as gateway:
        runner = LocalHarnessRunner(
            gateway=gateway,
            spec=_spec(),
            output_dir=tmp_path,
            model="scripted-counter-gateway-v1",
        )
        run = runner.run(task, group_id=task.id, sample_index=0)

    reward = ExternalCounterReward().score(task, run)

    assert run.process_completed
    assert run.eligible_for_training
    assert len(run.exchanges) == 2
    assert run.exchanges[0].response.completion.response_token_ids
    assert run.result["answer"] == 5
    assert reward.success
    assert reward.total == 1.0
    assert Path(run.stdout_path).exists()
    assert Path(run.stderr_path).exists()


def test_external_trainer_uses_only_eligible_runs(tmp_path) -> None:
    task = Task(
        "counter",
        "Start at 1. Add 4. Use the tools, then submit.",
        {"start": 1, "delta": 4},
    )
    with ModelGateway(ScriptedCounterBackend()) as gateway:
        runner = LocalHarnessRunner(
            gateway=gateway,
            spec=_spec(),
            output_dir=tmp_path,
            model="scripted-counter-gateway-v1",
        )
        first = runner.run(task, group_id=task.id, sample_index=0)
        second = runner.run(task, group_id=task.id, sample_index=1)
        invalid = runner.run(task, group_id=task.id, sample_index=2)

    first.record_reward(ExternalCounterReward().score(task, first))
    second.record_reward(ExternalCounterReward().score(task, second))
    first.total_reward = 1.0
    second.total_reward = 0.0
    second.success = False
    invalid.record_reward(ExternalCounterReward().score(task, invalid))
    invalid.error = "harness_exit_1"

    batch = ExternalRolloutBatch(
        (first, second, invalid),
        summarize_harness_runs((first, second, invalid)),
    )
    prepared = HarnessGRPOTrainer().prepare(batch)

    assert prepared.metadata["eligible_runs"] == 2
    assert prepared.metadata["excluded_runs"] == 1
    assert prepared.metadata["sequence_modes"] == {"per_model_call": 2}
    assert prepared.metadata["sequence_fallback_reasons"] == {"prompt_prefix_mismatch": 2}
    assert len(prepared.examples) == 4
    assert {round(example.advantage, 4) for example in prepared.examples} == {
        -1.0,
        1.0,
    }
    assert all(example.episode_id != invalid.id for example in prepared.examples)
    assert all(example.loss_mask.count(1) > 0 for example in prepared.examples)


def test_external_trainer_merges_prefix_extended_model_calls() -> None:
    first = SimpleNamespace(
        response=SimpleNamespace(
            completion=Completion(
                text="tool",
                prompt_token_ids=(1, 2),
                response_token_ids=(10, 11),
                response_logprobs=(-0.1, -0.2),
            )
        )
    )
    second = SimpleNamespace(
        response=SimpleNamespace(
            completion=Completion(
                text="done",
                prompt_token_ids=(1, 2, 10, 11, 20, 21),
                response_token_ids=(30, 31),
                response_logprobs=(-0.3, -0.4),
            )
        )
    )
    run = SimpleNamespace(
        id="episode",
        group_id="task",
        total_reward=1.0,
        success=True,
        exchanges=(first, second),
        task=SimpleNamespace(id="task"),
        harness_name="fake",
    )

    example, fallback = HarnessGRPOTrainer._continuous_example(run, advantage=1.5)

    assert example is not None
    assert fallback is None
    assert example.sequence_ids == (1, 2, 10, 11, 20, 21, 30, 31)
    assert example.old_logprobs == (0.0, 0.0, -0.1, -0.2, 0.0, 0.0, -0.3, -0.4)
    assert example.loss_mask == (0, 0, 1, 1, 0, 0, 1, 1)


def _fake_run(
    episode_id: str,
    *,
    group_id: str = "task",
    prompt_ids: tuple[int, ...] = (1, 2),
    response_ids: tuple[int, ...] = (3, 4),
    reward: float = 1.0,
) -> SimpleNamespace:
    completion = Completion(
        text="tool",
        prompt_token_ids=prompt_ids,
        response_token_ids=response_ids,
        response_logprobs=tuple(-0.1 for _ in response_ids),
    )
    exchange = SimpleNamespace(
        response=SimpleNamespace(completion=completion, tool_calls=()),
    )
    return SimpleNamespace(
        id=episode_id,
        group_id=group_id,
        total_reward=reward,
        success=True,
        exchanges=(exchange,),
        task=SimpleNamespace(id=group_id),
        harness_name="fake",
        eligible_for_training=True,
    )


def test_trainer_drops_chains_with_out_of_vocabulary_tokens() -> None:
    good = _fake_run("good", reward=1.0)
    negative = _fake_run("negative", prompt_ids=(-1, 2), reward=0.0)
    too_large = _fake_run("too-large", response_ids=(3, 99), reward=0.5)
    batch = ExternalRolloutBatch((good, negative, too_large), {})

    prepared = HarnessGRPOTrainer(vocab_size=10).prepare(batch)

    assert [example.episode_id for example in prepared.examples] == ["good"]
    assert prepared.metadata["dropped_out_of_vocab_runs"] == 2
    assert prepared.metadata["eligible_runs"] == 3
    assert prepared.metadata["excluded_runs"] == 0
    assert prepared.group_reward_means == {"task": 1.0}


def test_trainer_keeps_every_chain_without_a_vocabulary_limit() -> None:
    batch = ExternalRolloutBatch((_fake_run("a", reward=1.0), _fake_run("b", reward=0.0)), {})
    prepared = HarnessGRPOTrainer().prepare(batch)

    assert len(prepared.examples) == 2
    assert prepared.metadata["dropped_out_of_vocab_runs"] == 0


def test_invalid_vocab_size_is_rejected() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        HarnessGRPOTrainer(vocab_size=0)


def test_harness_spec_reads_max_turns_from_the_environment() -> None:
    assert HarnessSpec(name="h", command=("x",)).max_turns is None
    assert HarnessSpec(name="h", command=("x",), env={"TRAILRIG_MAX_TURNS": "3"}).max_turns == 3

    for value in ("0", "-2", "many"):
        spec = HarnessSpec(
            name="h",
            command=("x",),
            env={"TRAILRIG_MAX_TURNS": value},
        )
        with pytest.raises(ConfigurationError, match="TRAILRIG_MAX_TURNS"):
            _ = spec.max_turns


def test_parse_qwen_tool_calls() -> None:
    calls = parse_tool_calls('<tool_call>{"name":"increment","arguments":{"amount":4}}</tool_call>')

    assert len(calls) == 1
    assert calls[0].name == "increment"
    assert calls[0].arguments == '{"amount":4}'


def test_parse_qwen_xml_parameter_tool_calls() -> None:
    calls = parse_tool_calls(
        "<tool_call>\n<function=write>\n<parameter=path>\nanswer.txt\n"
        "</parameter>\n<parameter=content>\n42\n</parameter>\n"
        "</function>\n</tool_call>"
    )

    assert len(calls) == 1
    assert calls[0].name == "write"
    assert calls[0].arguments == '{"path":"answer.txt","content":"42"}'


def test_gateway_rejects_invalid_token_and_supports_streaming() -> None:
    with ModelGateway(ScriptedCounterBackend()) as gateway:
        payload = {
            "model": "scripted",
            "messages": [{"role": "user", "content": "Start at 1. Add 4."}],
            "stream": True,
        }
        headers = {
            "Authorization": f"Bearer {gateway.access_token}",
            "Content-Type": "application/json",
            "X-TrailRig-Session-ID": "stream-test",
        }
        request = urllib.request.Request(
            f"{gateway.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            stream = response.read().decode()

        unauthorized = urllib.request.Request(
            f"{gateway.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={**headers, "Authorization": "Bearer wrong"},
            method="POST",
        )
        try:
            urllib.request.urlopen(unauthorized, timeout=5)
        except urllib.error.HTTPError as exc:
            assert exc.code == 401
        else:
            raise AssertionError("invalid gateway token was accepted")

    assert "data: [DONE]" in stream
    assert "increment" in stream
