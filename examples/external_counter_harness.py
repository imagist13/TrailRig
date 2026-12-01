"""A dependency-free external harness used by TrailRig v0.2 tests."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = os.environ["OPENAI_BASE_URL"]
API_KEY = os.environ["OPENAI_API_KEY"]
MODEL = os.environ["TRAILRIG_MODEL"]
TASK = json.loads(os.environ["TRAILRIG_TASK_JSON"])
RESULT_FILE = Path(os.environ["TRAILRIG_RESULT_FILE"])
SESSION_ID = os.environ.get("TRAILRIG_SESSION_ID", "default")
MAX_TURNS = int(os.environ.get("TRAILRIG_MAX_TURNS", "4"))

SYSTEM_PROMPT = """You control a counter through tools.
Reply with exactly one JSON object:
{"tool":"increment","arguments":{"amount":4}}
or
{"tool":"answer","arguments":{"value":5}}
Do not include markdown or prose."""


def chat(messages: list[dict[str, object]]) -> dict[str, object]:
    body = json.dumps(
        {
            "model": MODEL,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 128,
        }
    ).encode()
    request = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
            "X-TrailRig-Session-ID": SESSION_ID,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode("utf-8", errors="replace")) from exc


def parse_action(message: dict[str, object]) -> tuple[str, dict[str, object]] | None:
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        function = tool_calls[0].get("function", {})
        name = function.get("name")
        arguments = function.get("arguments", "{}")
        if isinstance(name, str):
            parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
            return name, dict(parsed)
    content = message.get("content")
    if not isinstance(content, str):
        return None
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        return None
    payload = json.loads(match.group(0))
    name = payload.get("tool", payload.get("name"))
    arguments = payload.get("arguments", payload.get("args", {}))
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return None
    return name, arguments


def main() -> None:
    payload = TASK.get("payload", {})
    total = int(payload.get("start", 0))
    messages: list[dict[str, object]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": str(TASK["instruction"])},
        {
            "role": "user",
            "content": '{"tools":[{"name":"increment","arguments":{"amount":3}},'
            '{"name":"answer","arguments":{"value":5}}]}',
        },
    ]
    invalid_tool_calls = 0
    answer: int | None = None

    for _ in range(MAX_TURNS):
        response = chat(messages)
        choice = response["choices"][0]
        message = choice["message"]
        messages.append(
            {
                "role": "assistant",
                "content": message.get("content"),
                **({"tool_calls": message["tool_calls"]} if message.get("tool_calls") else {}),
            }
        )
        try:
            action = parse_action(message)
            if action is None:
                raise ValueError("no action")
            name, arguments = action
            if name == "increment":
                total += int(arguments["amount"])
                reveal_total = bool(payload.get("reveal_total", True))
                observation = (
                    json.dumps({"total": total})
                    if reveal_total
                    else json.dumps({"status": "incremented"})
                )
            elif name == "answer":
                answer = int(arguments["value"])
                observation = json.dumps({"status": "submitted"})
            else:
                raise ValueError(f"unknown tool {name}")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            invalid_tool_calls += 1
            observation = json.dumps({"error": str(exc)})
        messages.append({"role": "tool", "content": observation})
        if answer is not None:
            break

    RESULT_FILE.write_text(
        json.dumps(
            {
                "answer": answer,
                "invalid_tool_calls": invalid_tool_calls,
            }
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
