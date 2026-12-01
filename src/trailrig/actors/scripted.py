"""Deterministic actor used by the first runnable demo."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from trailrig.contracts import (
    Completion,
    Prompt,
    SamplingParams,
    stable_text_tokens,
)
from trailrig.errors import ActionParseError

_DELTA_PATTERN = re.compile(r"Add (-?\d+)", re.IGNORECASE)
_TOTAL_PATTERN = re.compile(r'"total"\s*:\s*(-?\d+)')


class ScriptedCounterActor:
    """Solve the built-in arithmetic task without an external model."""

    def __init__(self, error_every: int = 0) -> None:
        if error_every < 0:
            raise ValueError("error_every cannot be negative")
        self.error_every = error_every
        self.model_version = (
            "scripted-counter-v1" if error_every == 0 else f"scripted-counter-v1-e{error_every}"
        )

    def generate(
        self,
        prompts: Sequence[Prompt],
        sampling: SamplingParams,
    ) -> Sequence[Completion]:
        del sampling
        return [self._complete(prompt) for prompt in prompts]

    def _complete(self, prompt: Prompt) -> Completion:
        user_text = "\n".join(
            message.content for message in prompt.messages if message.role == "user"
        )
        tool_messages = [message.content for message in prompt.messages if message.role == "tool"]

        if tool_messages:
            match = _TOTAL_PATTERN.search(tool_messages[-1])
            if not match:
                raise ActionParseError("scripted actor could not read the current total")
            total = int(match.group(1))
            group_id = str(prompt.metadata.get("group_id", ""))
            sample_match = re.search(r":g(\d+)$", group_id)
            sample_index = int(
                prompt.metadata.get(
                    "sample_index",
                    sample_match.group(1) if sample_match else 0,
                )
            )
            make_error = (
                self.error_every > 0 and sample_index % self.error_every == self.error_every - 1
            )
            payload = {
                "tool": "answer",
                "arguments": {"value": total + 1 if make_error else total},
            }
        else:
            match = _DELTA_PATTERN.search(user_text)
            if not match:
                raise ActionParseError("scripted actor could not find an increment amount")
            payload = {"tool": "increment", "arguments": {"amount": int(match.group(1))}}

        text = json.dumps(payload, separators=(",", ":"))
        prompt_text = "\n".join(f"{message.role}:{message.content}" for message in prompt.messages)
        response_tokens = stable_text_tokens(text)
        return Completion(
            text=text,
            prompt_token_ids=stable_text_tokens(prompt_text),
            response_token_ids=response_tokens,
            response_logprobs=tuple(-0.01 for _ in response_tokens),
            finish_reason="stop",
            usage={"response_tokens": len(response_tokens)},
        )
