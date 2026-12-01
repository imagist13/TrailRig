"""Optional PyTRIO actor and optimizer adapters.

The SDK is imported lazily so TrailRig's dependency-free core and tests do not
require the hosted-service dependencies.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from trailrig.contracts import (
    Completion,
    Message,
    Prompt,
    SamplingParams,
)
from trailrig.errors import ConfigurationError
from trailrig.trainers.grpo import TokenTrainingExample, TrainingBatch, UpdateStats


def _import_pytrio() -> Any:
    try:
        import pytrio
    except ImportError as exc:
        raise ConfigurationError(
            "pytrio is not installed; run: pip install -e '.[pytrio]'"
        ) from exc
    return pytrio


def _message_payload(message: Message) -> dict[str, str]:
    payload = {"role": message.role, "content": message.content}
    if message.name:
        payload["name"] = message.name
    return payload


class PyTriOActor:
    """Generate completions while retaining PyTRIO token IDs and old logprobs."""

    def __init__(
        self,
        sampling_client: Any,
        tokenizer: Any,
        model_id: str,
        *,
        enable_thinking: bool = False,
        sdk: Any | None = None,
    ) -> None:
        self.sampling_client = sampling_client
        self.tokenizer = tokenizer
        self.model_version = model_id
        self.enable_thinking = enable_thinking
        self.sdk = sdk or _import_pytrio()

    @classmethod
    def connect(
        cls,
        base_model: str,
        *,
        model_path: str | None = None,
        api_key: str | None = None,
        enable_thinking: bool = False,
    ) -> PyTriOActor:
        """Create an actor against a base model or a saved PyTRIO weight path."""
        sdk = _import_pytrio()
        service_client = sdk.ServiceClient(api_key=api_key)
        sampling_client = service_client.create_sampling_client(
            base_model=base_model,
            model_path=model_path,
        )
        tokenizer = sampling_client.get_tokenizer()
        model_id = model_path or base_model
        return cls(
            sampling_client,
            tokenizer,
            model_id,
            enable_thinking=enable_thinking,
            sdk=sdk,
        )

    def generate(
        self,
        prompts: Sequence[Prompt],
        sampling: SamplingParams,
    ) -> Sequence[Completion]:
        return [self._generate_one(prompt, sampling) for prompt in prompts]

    def _render_prompt(self, prompt: Prompt) -> tuple[int, ...]:
        messages = [_message_payload(message) for message in prompt.messages]
        kwargs = {
            "tokenize": True,
            "add_generation_prompt": True,
            "enable_thinking": self.enable_thinking,
        }
        try:
            token_ids = self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking")
            token_ids = self.tokenizer.apply_chat_template(messages, **kwargs)

        if isinstance(token_ids, Mapping):
            token_ids = token_ids["input_ids"]
        elif hasattr(token_ids, "input_ids"):
            token_ids = token_ids.input_ids
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        if not token_ids or not all(isinstance(token, int) for token in token_ids):
            raise ConfigurationError("tokenizer chat template did not return integer token IDs")
        return tuple(int(token) for token in token_ids)

    def _generate_one(
        self,
        prompt: Prompt,
        sampling: SamplingParams,
    ) -> Completion:
        prompt_token_ids = self._render_prompt(prompt)
        model_input = self.sdk.ModelInput.from_ints(list(prompt_token_ids))
        sampling_params = self.sdk.SamplingParams(
            max_tokens=sampling.max_tokens,
            seed=sampling.seed,
            stop=list(sampling.stop) or None,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
        )
        started = time.perf_counter()
        response = self.sampling_client.sample(
            prompt=model_input,
            num_samples=1,
            sampling_params=sampling_params,
            return_text=True,
        ).result()
        latency_ms = (time.perf_counter() - started) * 1000
        if not response.sequences:
            raise ConfigurationError("PyTRIO returned no sampled sequence")
        sequence = response.sequences[0]
        response_token_ids = tuple(int(token) for token in sequence.tokens)
        response_logprobs = tuple(float(value) for value in sequence.logprobs)
        if len(response_token_ids) != len(response_logprobs):
            raise ConfigurationError("PyTRIO response tokens and logprobs have different lengths")
        text = sequence.text
        if text is None:
            text = self.tokenizer.decode(response_token_ids, skip_special_tokens=True)
        usage = {
            "input_tokens": int(getattr(response, "input_tokens", 0)),
            "output_tokens": int(getattr(response, "output_tokens", 0)),
            "latency_ms": latency_ms,
        }
        return Completion(
            text=str(text),
            prompt_token_ids=prompt_token_ids,
            response_token_ids=response_token_ids,
            response_logprobs=response_logprobs,
            finish_reason=str(getattr(sequence, "stop_reason", "stop")),
            usage=usage,
        )


class PyTRIOOptimizer:
    """Convert normalized TrailRig samples into PyTRIO policy datums."""

    name = "pytrio"

    def __init__(
        self,
        training_client: Any,
        *,
        learning_rate: float = 1e-5,
        loss_fn: str = "importance_sampling",
        loss_fn_config: Mapping[str, object] | None = None,
        max_examples: int = 32,
        max_sequence_tokens: int = 8192,
        sdk: Any | None = None,
    ) -> None:
        self.training_client = training_client
        self.learning_rate = learning_rate
        self.loss_fn = loss_fn
        self.loss_fn_config = dict(loss_fn_config) if loss_fn_config else None
        self.max_examples = max_examples
        self.max_sequence_tokens = max_sequence_tokens
        self.sdk = sdk or _import_pytrio()

    def to_datum(self, example: TokenTrainingExample) -> Any:
        """Create a right-shifted importance-sampling datum for one trajectory."""
        response_count = sum(example.loss_mask)
        if response_count < 1:
            raise ValueError("training example has no response tokens")
        if len(example.old_logprobs) != len(example.sequence_ids):
            raise ValueError("old logprobs must be aligned with the token sequence")
        if len(example.loss_mask) != len(example.sequence_ids):
            raise ValueError("loss mask must be aligned with the token sequence")
        if len(example.sequence_ids) > self.max_sequence_tokens:
            raise ValueError(
                f"sequence has {len(example.sequence_ids)} tokens; "
                f"limit is {self.max_sequence_tokens}"
            )

        advantages_by_token = [example.advantage if mask else 0.0 for mask in example.loss_mask]
        input_tokens = list(example.sequence_ids[:-1])
        target_tokens = list(example.sequence_ids[1:])
        old_logprobs = list(example.old_logprobs[1:])
        advantages = advantages_by_token[1:]
        if not (len(input_tokens) == len(target_tokens) == len(old_logprobs) == len(advantages)):
            raise ValueError("PyTRIO datum input arrays have inconsistent lengths")

        return self.sdk.Datum(
            model_input=self.sdk.ModelInput.from_ints(input_tokens),
            loss_fn_inputs={
                "target_tokens": target_tokens,
                "logprobs": old_logprobs,
                "advantages": advantages,
            },
        )

    def update(self, batch: TrainingBatch) -> UpdateStats:
        if not batch.examples:
            raise ValueError("cannot update PyTRIO with an empty training batch")
        if len(batch.examples) > self.max_examples:
            raise ValueError(
                f"batch has {len(batch.examples)} examples; limit is {self.max_examples}. "
                "Increase max_examples or split the group into multiple updates."
            )

        datums = [self.to_datum(example) for example in batch.examples]
        forward = self.training_client.forward_backward(
            datums,
            loss_fn=self.loss_fn,
            loss_fn_config=self.loss_fn_config,
        )
        optimize = self.training_client.optim_step(
            self.sdk.AdamParams(learning_rate=self.learning_rate)
        )
        result = forward.result()
        optimize.result()

        metrics = dict(getattr(result, "metrics", {}))
        advantages = [example.advantage for example in batch.examples]
        loss_tokens = sum(sum(example.loss_mask) for example in batch.examples)
        return UpdateStats(
            examples=len(batch.examples),
            tokens=loss_tokens,
            mean_advantage=sum(advantages) / len(advantages),
            max_abs_advantage=max(abs(value) for value in advantages),
            objective_proxy=float(metrics.get("loss_mean", 0.0)),
            optimizer=self.name,
        )
