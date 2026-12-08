"""Model backends used by the OpenAI-compatible model gateway."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from trailrig.contracts import Completion, stable_text_tokens
from trailrig.errors import ConfigurationError
from trailrig.gateway.contracts import (
    ChatCompletionRequest,
    GatewayCompletion,
    OpenAIToolCall,
)

_TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_QWEN_FUNCTION_PATTERN = re.compile(
    r"<function=([^>\s]+)>\s*(.*?)\s*</function>",
    re.DOTALL,
)
_QWEN_PARAMETER_PATTERN = re.compile(
    r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)
_DELTA_PATTERN = re.compile(r"Add\s+(-?\d+)", re.IGNORECASE)
_TOTAL_PATTERN = re.compile(r'"total"\s*:\s*(-?\d+)')


class ChatModelBackend(Protocol):
    """Generate a normalized completion from an OpenAI chat request."""

    model_version: str

    def complete(
        self,
        request: ChatCompletionRequest,
        *,
        session_id: str = "default",
    ) -> GatewayCompletion: ...


def _request_text(messages: Sequence[Mapping[str, object]]) -> str:
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role", "unknown"))
        content = message.get("content", "")
        parts.append(f"<{role}>{content}</{role}>")
    return "\n".join(parts)


class ScriptedCounterBackend:
    """Dependency-free backend used by gateway and external-harness tests."""

    model_version = "scripted-counter-gateway-v1"

    def complete(
        self,
        request: ChatCompletionRequest,
        *,
        session_id: str = "default",
    ) -> GatewayCompletion:
        del session_id
        user_text = "\n".join(
            str(message.get("content", ""))
            for message in request.messages
            if message.get("role") == "user"
        )
        tool_text = "\n".join(
            str(message.get("content", ""))
            for message in request.messages
            if message.get("role") == "tool"
        )
        if tool_text:
            match = _TOTAL_PATTERN.search(tool_text)
            if not match:
                raise ConfigurationError("scripted gateway could not read current total")
            payload = {"tool": "answer", "arguments": {"value": int(match.group(1))}}
        else:
            match = _DELTA_PATTERN.search(user_text)
            if not match:
                raise ConfigurationError("scripted gateway could not find increment amount")
            payload = {"tool": "increment", "arguments": {"amount": int(match.group(1))}}

        text = json.dumps(payload, separators=(",", ":"))
        response_tokens = stable_text_tokens(text)
        completion = Completion(
            text=text,
            prompt_token_ids=stable_text_tokens(_request_text(request.messages)),
            response_token_ids=response_tokens,
            response_logprobs=tuple(-0.01 for _ in response_tokens),
            finish_reason="stop",
            usage={"response_tokens": len(response_tokens)},
        )
        return GatewayCompletion(completion=completion)


def _parse_tool_payload(payload: object, index: int) -> OpenAIToolCall:
    if not isinstance(payload, Mapping):
        raise ValueError("tool call payload must be an object")
    function = payload.get("function")
    source = function if isinstance(function, Mapping) else payload
    name = source.get("name")
    arguments = source.get("arguments", {})
    if not isinstance(name, str) or not name:
        raise ValueError("tool call name is missing")
    if not isinstance(arguments, (Mapping, str)):
        raise ValueError("tool call arguments must be an object or JSON string")
    return OpenAIToolCall(
        id=f"call_{index}",
        name=name,
        arguments=(
            arguments
            if isinstance(arguments, str)
            else json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
        ),
    )


def parse_tool_calls(text: str) -> tuple[OpenAIToolCall, ...]:
    """Parse Qwen-style <tool_call> blocks into OpenAI tool calls."""
    calls: list[OpenAIToolCall] = []
    for tool_block in _TOOL_CALL_PATTERN.finditer(text):
        block = tool_block.group(1)
        function_matches = list(_QWEN_FUNCTION_PATTERN.finditer(block))
        if function_matches:
            for function_match in function_matches:
                arguments = {
                    parameter.group(1): parameter.group(2).strip()
                    for parameter in _QWEN_PARAMETER_PATTERN.finditer(function_match.group(2))
                }
                calls.append(
                    OpenAIToolCall(
                        id=f"call_{len(calls)}",
                        name=function_match.group(1),
                        arguments=json.dumps(
                            arguments,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    )
                )
            continue
        try:
            payload = json.loads(block)
            calls.append(_parse_tool_payload(payload, len(calls)))
        except (json.JSONDecodeError, ValueError):
            continue
    return tuple(calls)


def normalize_messages_for_qwen(
    messages: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Convert OpenAI tool arguments into the mapping Qwen templates expect."""
    normalized: list[dict[str, object]] = []
    for raw_message in messages:
        message = dict(raw_message)
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            normalized.append(message)
            continue
        normalized_calls: list[object] = []
        for raw_call in tool_calls:
            if not isinstance(raw_call, Mapping):
                normalized_calls.append(raw_call)
                continue
            call = dict(raw_call)
            function = call.get("function")
            if isinstance(function, Mapping):
                normalized_function = dict(function)
                arguments = normalized_function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        parsed_arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        parsed_arguments = arguments
                    normalized_function["arguments"] = parsed_arguments
                call["function"] = normalized_function
            normalized_calls.append(call)
        message["tool_calls"] = normalized_calls
        normalized.append(message)
    return normalized


@dataclass(frozen=True, slots=True)
class PromptMemo:
    """The exact tokens sampled for one turn, replayed into later prompts.

    Harnesses echo the assistant message in their own serialization before the
    next request. Re-rendering that echo can change the tokens (tool calls are
    reformatted, whitespace moves), which breaks the token-prefix chain a
    multi-turn training sequence needs. Substituting the raw sampled text back
    into the echoed message keeps every earlier turn a strict token prefix.
    """

    prompt_token_ids: tuple[int, ...]
    response_token_ids: tuple[int, ...]
    response_text: str


def _is_token_prefix(expected: Sequence[int], candidate: Sequence[int]) -> bool:
    return len(candidate) >= len(expected) and tuple(candidate[: len(expected)]) == tuple(expected)


def _substitute_memos(
    messages: Sequence[Mapping[str, object]],
    memos: Sequence[PromptMemo],
) -> list[dict[str, object]] | None:
    """Replace echoed assistant messages with the text that produced them."""
    assistant_indices = [
        index for index, message in enumerate(messages) if message.get("role") == "assistant"
    ]
    if not assistant_indices:
        return None
    substituted = [dict(message) for message in messages]
    changed = False
    for index, memo in zip(reversed(assistant_indices), reversed(memos), strict=False):
        if not memo.response_text:
            continue
        message = dict(substituted[index])
        message["content"] = memo.response_text
        message.pop("tool_calls", None)
        substituted[index] = message
        changed = True
    return substituted if changed else None


def tokenizer_vocab_size(tokenizer: object) -> int | None:
    """Largest token ID a tokenizer can emit, when it exposes a usable size.

    ``vocab_size`` excludes added special tokens while ``len(tokenizer)``
    includes them, and the embedding matrix is sized for the latter; Qwen 3.5
    emits IDs above ``vocab_size``, so filtering with it drops valid chains.
    """
    try:
        size: object = len(tokenizer)  # type: ignore[arg-type]
    except TypeError:
        size = None
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        size = getattr(tokenizer, "vocab_size", None)
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        return None
    return size


class PyTriOSamplingBackend:
    """Render chat requests and sample through a PyTRIO SamplingClient."""

    def __init__(
        self,
        sampling_client: Any,
        tokenizer: Any,
        model_version: str,
        *,
        enable_thinking: bool = False,
        sdk: Any | None = None,
    ) -> None:
        self.sampling_client = sampling_client
        self.tokenizer = tokenizer
        self.model_version = model_version
        self.enable_thinking = enable_thinking
        self.sdk = sdk
        self._memos: dict[str, list[PromptMemo]] = {}
        self._memo_lock = threading.Lock()

    @property
    def vocab_size(self) -> int | None:
        """Tokenizer vocabulary size, when the tokenizer exposes a usable one."""
        return tokenizer_vocab_size(self.tokenizer)

    def begin_session(self, session_id: str) -> None:
        """Start a fresh prefix chain for a new harness session."""
        with self._memo_lock:
            self._memos[session_id] = []

    def end_session(self, session_id: str) -> None:
        with self._memo_lock:
            self._memos.pop(session_id, None)

    @classmethod
    def connect(
        cls,
        base_model: str,
        *,
        model_path: str | None = None,
        enable_thinking: bool = False,
    ) -> PyTriOSamplingBackend:
        try:
            import pytrio
        except ImportError as exc:
            raise ConfigurationError(
                "pytrio is not installed; run: pip install -e '.[pytrio]'"
            ) from exc
        service = pytrio.ServiceClient()
        sampling_client = service.create_sampling_client(
            base_model=base_model,
            model_path=model_path,
        )
        return cls(
            sampling_client,
            sampling_client.get_tokenizer(),
            model_path or base_model,
            enable_thinking=enable_thinking,
            sdk=pytrio,
        )

    def _render_prompt(
        self,
        request: ChatCompletionRequest,
        *,
        memos: Sequence[PromptMemo] = (),
    ) -> tuple[tuple[int, ...], bool | None, str | None]:
        """Render the prompt, replaying sampled turns when it keeps the prefix.

        Returns the token IDs plus whether the previous turn's prompt and
        response are a strict token prefix of the result (``None`` on the first
        turn, where there is nothing to preserve), and a fallback reason when
        the rendered request cannot continue the previous token chain.
        """
        messages = normalize_messages_for_qwen(request.messages)
        if memos:
            substituted = _substitute_memos(messages, memos)
            if substituted is None:
                return (
                    self._apply_chat_template(messages, request),
                    False,
                    "missing_assistant_echo",
                )
            candidate = self._apply_chat_template(substituted, request)
            previous = memos[-1]
            expected = previous.prompt_token_ids + previous.response_token_ids
            if _is_token_prefix(expected, candidate):
                return candidate, True, None
            return (
                self._apply_chat_template(messages, request),
                False,
                "rendered_prefix_mismatch",
            )
        return self._apply_chat_template(messages, request), None, None

    def _apply_chat_template(
        self,
        messages: Sequence[Mapping[str, object]],
        request: ChatCompletionRequest,
    ) -> tuple[int, ...]:
        kwargs: dict[str, object] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "enable_thinking": self.enable_thinking,
        }
        if request.tools:
            kwargs["tools"] = list(request.tools)
        try:
            token_ids = self.tokenizer.apply_chat_template(
                messages,
                **kwargs,
            )
        except TypeError:
            kwargs.pop("enable_thinking", None)
            if "tools" in kwargs:
                try:
                    token_ids = self.tokenizer.apply_chat_template(
                        messages,
                        **kwargs,
                    )
                except TypeError:
                    kwargs.pop("tools", None)
                    token_ids = self.tokenizer.apply_chat_template(
                        messages,
                        **kwargs,
                    )
            else:
                token_ids = self.tokenizer.apply_chat_template(
                    messages,
                    **kwargs,
                )

        if isinstance(token_ids, Mapping):
            token_ids = token_ids["input_ids"]
        elif hasattr(token_ids, "input_ids"):
            token_ids = token_ids.input_ids
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        if not token_ids or not all(isinstance(token, int) for token in token_ids):
            raise ConfigurationError("chat template did not return integer token IDs")
        return tuple(int(token) for token in token_ids)

    def complete(
        self,
        request: ChatCompletionRequest,
        *,
        session_id: str = "default",
    ) -> GatewayCompletion:
        sdk = self.sdk
        if sdk is None:
            raise ConfigurationError("PyTRIO SDK is not configured")
        with self._memo_lock:
            memos = tuple(self._memos.get(session_id, ()))
        prompt_token_ids, prefix_preserved, prefix_fallback = self._render_prompt(
            request,
            memos=memos,
        )
        params = request.sampling
        sampling_params = sdk.SamplingParams(
            max_tokens=params.max_tokens,
            seed=params.seed,
            stop=list(params.stop) or None,
            temperature=params.temperature,
            top_p=params.top_p,
        )
        response = self.sampling_client.sample(
            prompt=sdk.ModelInput.from_ints(list(prompt_token_ids)),
            num_samples=1,
            sampling_params=sampling_params,
            return_text=True,
        ).result()
        if not response.sequences:
            raise ConfigurationError("PyTRIO returned no sampled sequence")
        sequence = response.sequences[0]
        response_token_ids = tuple(int(token) for token in sequence.tokens)
        response_logprobs = tuple(float(value) for value in sequence.logprobs)
        if len(response_token_ids) != len(response_logprobs):
            raise ConfigurationError("response token and logprob lengths differ")
        text = sequence.text
        if text is None:
            text = self.tokenizer.decode(response_token_ids, skip_special_tokens=True)
        raw_text = str(text)
        tool_calls = parse_tool_calls(raw_text)
        memo = PromptMemo(prompt_token_ids, response_token_ids, raw_text)
        with self._memo_lock:
            self._memos.setdefault(session_id, []).append(memo)
        usage: dict[str, Any] = {
            "input_tokens": int(getattr(response, "input_tokens", 0)),
            "output_tokens": int(getattr(response, "output_tokens", 0)),
        }
        if prefix_preserved is not None:
            usage["prompt_prefix_preserved"] = prefix_preserved
            usage["prompt_prefix_mode"] = "preserved" if prefix_preserved else "fallback"
        if prefix_fallback is not None:
            usage["prompt_prefix_fallback"] = prefix_fallback
        completion = Completion(
            text=raw_text,
            prompt_token_ids=prompt_token_ids,
            response_token_ids=response_token_ids,
            response_logprobs=response_logprobs,
            finish_reason=str(getattr(sequence, "stop_reason", "stop")),
            usage=usage,
        )
        return GatewayCompletion(completion=completion, tool_calls=tool_calls)
