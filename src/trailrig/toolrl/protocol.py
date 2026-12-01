"""Prompt rendering and completion normalization for ToolRL."""

from __future__ import annotations

from typing import Any

EMPTY_THINK_BLOCK = "<think>\n\n</think>\n\n"
GENERATION_PROMPT = "<|im_start|>assistant\n"
THINK_PREFIX = "<think>\n"


def render_prompt(
    tokenizer: Any,
    instruction: str,
    user_input: str,
    *,
    think_prefill: bool = False,
) -> str:
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": user_input},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=think_prefill,
    )
    if think_prefill:
        return text
    suffix = GENERATION_PROMPT + EMPTY_THINK_BLOCK
    if text.endswith(suffix):
        return text[: -len(EMPTY_THINK_BLOCK)]
    return text


def build_prompt(
    tokenizer: Any,
    instruction: str,
    user_input: str,
    *,
    think_prefill: bool = False,
) -> list[int]:
    text = render_prompt(
        tokenizer,
        instruction,
        user_input,
        think_prefill=think_prefill,
    )
    return [int(token) for token in tokenizer.encode(text, add_special_tokens=False)]


def stop_sequences(tokenizer: Any) -> list[str]:
    values = [getattr(tokenizer, "eos_token", None), "<|im_end|>"]
    return list(dict.fromkeys(value for value in values if value))


def completion_to_response(
    text: str,
    tokenizer: Any,
    *,
    think_prefill: bool = False,
) -> str:
    value = text.rstrip()
    for stop in stop_sequences(tokenizer):
        if value.endswith(stop):
            value = value[: -len(stop)].rstrip()
    return (THINK_PREFIX if think_prefill else "") + value
