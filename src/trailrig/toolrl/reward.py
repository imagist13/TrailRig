"""Fine-grained ToolRL reward."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

_RESPONSE_ONLY = re.compile(r"^<think>.*?</think>\n<response>.*?</response>$", re.DOTALL)
_TOOL_ONLY = re.compile(r"^<think>.*?</think>\n<tool_call>\n.*?\n</tool_call>$", re.DOTALL)
_TOOL_AND_RESPONSE = re.compile(
    r"^<think>.*?</think>\n<tool_call>\n.*?\n</tool_call>\n"
    r"<response>.*?</response>$",
    re.DOTALL,
)
_THINK_ONLY = re.compile(r"^<think>.*?</think>$", re.DOTALL)


@dataclass(frozen=True, slots=True)
class RewardConfig:
    correct_max: float = 3.0
    format_max: float = 1.0
    normalize_think_newline: bool = True


@dataclass(frozen=True, slots=True)
class ToolRewardResult:
    reward: float
    format_reward: float
    correct_reward: float
    exact_match: bool


def _format_reward(response: str, ground_truth: str, config: RewardConfig) -> float:
    has_tool = "<tool_call>" in ground_truth
    has_response = "<response>" in ground_truth
    if has_response and not has_tool:
        pattern = _RESPONSE_ONLY
    elif has_tool and not has_response:
        pattern = _TOOL_ONLY
    elif has_tool and has_response:
        pattern = _TOOL_AND_RESPONSE
    else:
        pattern = _THINK_ONLY
    ok = pattern.search(response) is not None
    if has_response:
        ok = ok and response.count("<response>") == 1 and response.count("</response>") == 1
    if has_tool:
        ok = ok and response.count("<tool_call>") == 1 and response.count("</tool_call>") == 1
    return config.format_max if ok else 0.0


def _parse_calls(text: str) -> list[dict[str, Any]]:
    if "<tool_call>" not in text or "</tool_call>" not in text:
        raise ValueError("missing tool call block")
    block = text.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip()
    calls = [json.loads(line) for line in block.splitlines() if line.strip()]
    if not all(
        isinstance(call, dict)
        and isinstance(call.get("name"), str)
        and isinstance(call.get("parameters"), dict)
        for call in calls
    ):
        raise ValueError("invalid tool call")
    return calls


def _jaccard(left: list[Any], right: list[Any]) -> float:
    if left == right:
        return 1.0
    if not left or not right:
        return 0.0
    left_counter = Counter(left)
    right_counter = Counter(right)
    intersection = sum(
        min(left_counter[key], right_counter[key])
        for key in left_counter.keys() & right_counter.keys()
    )
    union = len(left) + len(right) - intersection
    return intersection / union if union else 0.0


def _correctness(
    response: str,
    ground_truth: str,
    config: RewardConfig,
) -> tuple[float, bool]:
    if "<tool_call>" not in ground_truth:
        return 0.0, False
    expected = _parse_calls(ground_truth)
    try:
        predicted = _parse_calls(response)
    except (json.JSONDecodeError, ValueError):
        return -config.correct_max, False
    if predicted == expected:
        return config.correct_max, True

    score = _jaccard(
        [call["name"] for call in expected],
        [call["name"] for call in predicted],
    )
    denominator = 1.0
    used: set[int] = set()
    for expected_call in expected:
        expected_params = expected_call["parameters"]
        denominator += 1.0 + len(expected_params)
        best_index = -1
        best_score = 0.0
        for index, predicted_call in enumerate(predicted):
            if index in used or predicted_call["name"] != expected_call["name"]:
                continue
            predicted_params = predicted_call["parameters"]
            param_score = _jaccard(
                list(expected_params.keys()),
                list(predicted_params.keys()),
            )
            value_score = sum(
                1.0
                for key, value in expected_params.items()
                if key in predicted_params and predicted_params[key] == value
            )
            if param_score + value_score > best_score:
                best_index = index
                best_score = param_score + value_score
        if best_index >= 0:
            used.add(best_index)
            score += best_score
    mapped = (2 * config.correct_max) * score / denominator - config.correct_max
    return mapped, False


def score_response(
    response: str,
    ground_truth: str,
    config: RewardConfig | None = None,
) -> ToolRewardResult:
    config = config or RewardConfig()
    value = response.strip()
    if config.normalize_think_newline:
        value = value.replace("</think>\n\n", "</think>\n", 1)
    format_reward = _format_reward(value, ground_truth, config)
    correct_reward, exact_match = _correctness(value, ground_truth, config)
    return ToolRewardResult(
        reward=format_reward + correct_reward,
        format_reward=format_reward,
        correct_reward=correct_reward,
        exact_match=exact_match,
    )
