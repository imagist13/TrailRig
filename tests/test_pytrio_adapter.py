from dataclasses import dataclass

import pytest

from trailrig.contracts import Message, Prompt, SamplingParams
from trailrig.gateway.backends import normalize_messages_for_qwen
from trailrig.integrations.pytrio_backend import PyTriOActor, PyTRIOOptimizer
from trailrig.trainers.grpo import TokenTrainingExample, TrainingBatch


class _FakeModelInput:
    def __init__(self, tokens):
        self.tokens = list(tokens)

    @classmethod
    def from_ints(cls, tokens):
        return cls(tokens)


class _FakeSamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _FakeDatum:
    def __init__(self, *, model_input, loss_fn_inputs):
        self.model_input = model_input
        self.loss_fn_inputs = loss_fn_inputs


class _FakeAdamParams:
    def __init__(self, *, learning_rate):
        self.learning_rate = learning_rate


class _FakeSDK:
    ModelInput = _FakeModelInput
    SamplingParams = _FakeSamplingParams
    Datum = _FakeDatum
    AdamParams = _FakeAdamParams


class _FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["add_generation_prompt"] is True
        assert messages[-1]["role"] == "user"
        return [10, 11, 12]

    def decode(self, tokens, skip_special_tokens=True):
        del skip_special_tokens
        return " ".join(str(token) for token in tokens)


class _FakeSequence:
    tokens = [20, 21]
    logprobs = [-0.25, -0.5]
    text = '{"tool":"increment","arguments":{"amount":4}}'
    stop_reason = "stop"


class _FakeSampleResponse:
    sequences = [_FakeSequence()]
    input_tokens = 3
    output_tokens = 2


class _FakeFuture:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class _FakeSamplingClient:
    def sample(self, **kwargs):
        self.kwargs = kwargs
        return _FakeFuture(_FakeSampleResponse())


def test_pytrio_actor_preserves_token_trace() -> None:
    sampling_client = _FakeSamplingClient()
    actor = PyTriOActor(
        sampling_client,
        _FakeTokenizer(),
        "fake-model",
        sdk=_FakeSDK,
    )
    prompt = Prompt(
        (Message("user", "Start at 1. Add 4."),),
        task_id="counter",
    )

    completion = actor.generate(
        [prompt],
        SamplingParams(temperature=0.8, max_tokens=32),
    )[0]

    assert completion.prompt_token_ids == (10, 11, 12)
    assert completion.response_token_ids == (20, 21)
    assert completion.response_logprobs == (-0.25, -0.5)
    assert completion.usage["output_tokens"] == 2
    assert sampling_client.kwargs["num_samples"] == 1


@dataclass
class _ForwardResult:
    metrics: dict[str, float]


class _FakeTrainingClient:
    def __init__(self):
        self.data = None
        self.loss_fn = None
        self.learning_rate = None

    def forward_backward(self, data, loss_fn, loss_fn_config):
        self.data = data
        self.loss_fn = loss_fn
        self.loss_fn_config = loss_fn_config
        return _FakeFuture(_ForwardResult({"loss_mean": 0.75}))

    def optim_step(self, params):
        self.learning_rate = params.learning_rate
        return _FakeFuture(None)


def test_pytrio_optimizer_builds_shifted_importance_sampling_datum() -> None:
    training_client = _FakeTrainingClient()
    optimizer = PyTRIOOptimizer(
        training_client,
        learning_rate=2e-5,
        sdk=_FakeSDK,
    )
    example = TokenTrainingExample(
        group_id="counter",
        episode_id="episode",
        turn_index=0,
        sequence_ids=(10, 11, 20, 21, 22),
        old_logprobs=(0.0, 0.0, -0.1, -0.2, -0.3),
        loss_mask=(0, 0, 1, 1, 1),
        advantage=1.5,
        reward=1.0,
        metadata={},
    )
    batch = TrainingBatch((example,), {"counter": 0.5}, {})

    stats = optimizer.update(batch)

    datum = training_client.data[0]
    assert datum.model_input.tokens == [10, 11, 20, 21]
    assert datum.loss_fn_inputs["target_tokens"] == [11, 20, 21, 22]
    assert datum.loss_fn_inputs["logprobs"] == [0.0, -0.1, -0.2, -0.3]
    assert datum.loss_fn_inputs["advantages"] == [0.0, 1.5, 1.5, 1.5]
    assert training_client.loss_fn == "importance_sampling"
    assert training_client.learning_rate == 2e-5
    assert stats.objective_proxy == 0.75


def test_pytrio_optimizer_rejects_misaligned_logprobs() -> None:
    optimizer = PyTRIOOptimizer(_FakeTrainingClient(), sdk=_FakeSDK)
    example = TokenTrainingExample(
        group_id="counter",
        episode_id="episode",
        turn_index=0,
        sequence_ids=(10, 20, 21),
        old_logprobs=(0.0,),
        loss_mask=(0, 1, 1),
        advantage=1.0,
        reward=1.0,
        metadata={},
    )

    with pytest.raises(ValueError, match="aligned with the token sequence"):
        optimizer.to_datum(example)


def test_normalize_qwen_tool_arguments_from_json_string() -> None:
    messages = normalize_messages_for_qwen(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {
                            "name": "write",
                            "arguments": '{"path":"answer.txt","content":"42"}',
                        },
                    }
                ],
            }
        ]
    )

    assert messages[0]["tool_calls"][0]["function"]["arguments"] == {
        "path": "answer.txt",
        "content": "42",
    }
