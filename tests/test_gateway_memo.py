"""Tests for prefix-preserving rendering and the per-session turn limit."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from trailrig.contracts import Completion, SamplingParams, stable_text_tokens
from trailrig.gateway.backends import (
    PyTriOSamplingBackend,
    normalize_messages_for_qwen,
    tokenizer_vocab_size,
)
from trailrig.gateway.contracts import ChatCompletionRequest, GatewayCompletion
from trailrig.gateway.server import ModelGateway

_ROLE_TOKENS = {"system": 1, "user": 2, "tool": 4}
_ASSISTANT_START = 5
_MESSAGE_END = 6
_TEXT_BASE = 16
_VOCAB_SIZE = _TEXT_BASE + 128


def _encode(text: str) -> list[int]:
    return [_TEXT_BASE + ord(character) for character in text]


def test_vocab_size_counts_added_tokens() -> None:
    class _AddedTokens:
        vocab_size = 10

        def __len__(self) -> int:
            return 12

    class _NoLen:
        vocab_size = 10

    assert tokenizer_vocab_size(_AddedTokens()) == 12
    assert tokenizer_vocab_size(_NoLen()) == 10
    assert tokenizer_vocab_size(object()) is None


class _TemplateTokenizer:
    """ChatML-like template: the generation prompt opens the assistant turn.

    A tool-call message is rendered from its structured ``tool_calls`` and
    ignores ``content``, exactly like the harness serialization that breaks
    prefix continuity without a memo.
    """

    vocab_size = _VOCAB_SIZE

    def apply_chat_template(
        self,
        messages: list[dict[str, object]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
        tools: list[object] | None = None,
    ) -> list[int]:
        del tokenize, enable_thinking, tools
        ids: list[int] = []
        for message in messages:
            if message.get("role") == "assistant":
                ids.append(_ASSISTANT_START)
                tool_calls = message.get("tool_calls")
                if tool_calls:
                    ids.extend(_encode(json.dumps(tool_calls, sort_keys=True)))
                else:
                    ids.extend(_encode(str(message.get("content") or "")))
            else:
                ids.append(_ROLE_TOKENS[str(message.get("role"))])
                ids.extend(_encode(str(message.get("content") or "")))
            ids.append(_MESSAGE_END)
        if add_generation_prompt:
            ids.append(_ASSISTANT_START)
        return ids

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(chr(token - _TEXT_BASE) for token in token_ids)


class _SamplingClient:
    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)

    def sample(
        self,
        *,
        prompt: object,
        num_samples: int,
        sampling_params: object,
        return_text: bool,
    ) -> object:
        del num_samples, sampling_params, return_text
        text = self._texts.pop(0)
        tokens = _encode(text)
        sequence = SimpleNamespace(
            tokens=tokens,
            logprobs=[-0.1] * len(tokens),
            text=text,
            stop_reason="stop",
        )
        response = SimpleNamespace(
            sequences=[sequence],
            input_tokens=len(prompt),  # type: ignore[arg-type]
            output_tokens=len(tokens),
        )
        return SimpleNamespace(result=lambda: response)


_FAKE_SDK = SimpleNamespace(
    SamplingParams=lambda **kwargs: SimpleNamespace(**kwargs),
    ModelInput=SimpleNamespace(from_ints=lambda ids: ids),
)


def _request(messages: list[dict[str, object]]) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="fake",
        messages=tuple(messages),
        sampling=SamplingParams(max_tokens=32),
    )


def _tool_call_message() -> dict[str, object]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "increment", "arguments": '{"amount":4}'},
            }
        ],
    }


def test_memo_replays_sampled_turns_and_preserves_the_token_prefix() -> None:
    raw1 = '<tool_call>{"name":"increment","arguments":{"amount":4}}</tool_call>'
    raw2 = '<tool_call>{"name":"answer","arguments":{"value":5}}</tool_call>'
    raw3 = "done"
    tokenizer = _TemplateTokenizer()
    backend = PyTriOSamplingBackend(
        _SamplingClient([raw1, raw2, raw3]),
        tokenizer,
        "fake",
        sdk=_FAKE_SDK,
    )
    backend.begin_session("memo")

    first = backend.complete(_request([{"role": "user", "content": "task"}]), session_id="memo")
    second_request = _request(
        [
            {"role": "user", "content": "task"},
            _tool_call_message(),
            {"role": "tool", "tool_call_id": "call_0", "content": '{"total":5}'},
        ]
    )
    second = backend.complete(second_request, session_id="memo")
    third_request = _request(
        [
            {"role": "user", "content": "task"},
            _tool_call_message(),
            {"role": "tool", "tool_call_id": "call_0", "content": '{"total":5}'},
            _tool_call_message(),
            {"role": "tool", "tool_call_id": "call_0", "content": '{"accepted":true}'},
        ]
    )
    third = backend.complete(third_request, session_id="memo")

    previous = first.completion.prompt_token_ids + first.completion.response_token_ids
    assert second.completion.prompt_token_ids[: len(previous)] == previous
    assert second.completion.usage["prompt_prefix_preserved"] is True
    assert second.completion.usage["prompt_prefix_mode"] == "preserved"

    previous = second.completion.prompt_token_ids + second.completion.response_token_ids
    assert third.completion.prompt_token_ids[: len(previous)] == previous
    assert third.completion.usage["prompt_prefix_preserved"] is True

    # Without the memo the harness serialization of the tool call would be
    # tokenized instead of the raw sampled text, breaking the chain.
    natural = tokenizer.apply_chat_template(
        normalize_messages_for_qwen(second_request.messages),
        add_generation_prompt=True,
    )
    assert tuple(natural) != second.completion.prompt_token_ids

    assert "prompt_prefix_preserved" not in first.completion.usage


def test_memo_reports_a_broken_chain_instead_of_hiding_it() -> None:
    tokenizer = _TemplateTokenizer()
    backend = PyTriOSamplingBackend(
        _SamplingClient(["one", "two"]),
        tokenizer,
        "fake",
        sdk=_FAKE_SDK,
    )
    backend.begin_session("diverged")
    backend.complete(_request([{"role": "user", "content": "task"}]), session_id="diverged")

    # The harness dropped the echoed assistant turn, so the previous prompt is
    # no longer a prefix of the new one.
    follow_up = backend.complete(
        _request([{"role": "user", "content": "unrelated"}]),
        session_id="diverged",
    )

    assert follow_up.completion.usage["prompt_prefix_preserved"] is False
    assert follow_up.completion.usage["prompt_prefix_mode"] == "fallback"
    assert follow_up.completion.usage["prompt_prefix_fallback"] == "missing_assistant_echo"


class _EchoBackend:
    model_version = "echo"

    def complete(
        self,
        request: ChatCompletionRequest,
        *,
        session_id: str = "default",
    ) -> GatewayCompletion:
        del request, session_id
        tokens = stable_text_tokens("x")
        completion = Completion(
            text="x",
            prompt_token_ids=(1, 2),
            response_token_ids=tokens,
            response_logprobs=tuple(-0.1 for _ in tokens),
            usage={},
        )
        return GatewayCompletion(completion=completion)


def _post(
    gateway: ModelGateway,
    payload: dict[str, object],
    *,
    session_id: str,
) -> tuple[int, dict[str, object]]:
    request = urllib.request.Request(
        gateway.base_url + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-api-key": session_id},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def test_gateway_rejects_requests_past_max_turns_and_marks_the_session() -> None:
    payload = {"model": "echo", "messages": [{"role": "user", "content": "hi"}]}
    with ModelGateway(_EchoBackend(), max_turns=2) as gateway:
        gateway.begin_session("limited", "task", "task")
        assert _post(gateway, payload, session_id="limited")[0] == 200
        assert _post(gateway, payload, session_id="limited")[0] == 200

        status, body = _post(gateway, payload, session_id="limited")
        assert status == 400
        assert "max_turns=2" in body["error"]["message"]
        assert gateway.session_limited("limited") is True

        # Another session still has its full budget.
        gateway.begin_session("other", "task", "task")
        assert _post(gateway, payload, session_id="other")[0] == 200

        gateway.end_session("limited")
        assert gateway.session_limited("limited") is False


def test_gateway_without_a_turn_limit_accepts_any_number_of_calls() -> None:
    payload = {"model": "echo", "messages": [{"role": "user", "content": "hi"}]}
    with ModelGateway(_EchoBackend()) as gateway:
        gateway.begin_session("unlimited", "task", "task")
        for _ in range(5):
            assert _post(gateway, payload, session_id="unlimited")[0] == 200
        assert gateway.session_limited("unlimited") is False


def test_invalid_max_turns_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_turns"):
        ModelGateway(_EchoBackend(), max_turns=0)
