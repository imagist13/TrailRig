"""Dependency-free parser for JSON tool actions."""

from __future__ import annotations

import json
from typing import Any

from trailrig.contracts import Action, Completion
from trailrig.errors import ActionParseError


class JsonActionParser:
    """Parse JSON objects such as {"tool": "...", "arguments": {...}}."""

    def parse(self, completion: Completion) -> Action:
        text = completion.text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3 and lines[-1].strip() == "```":
                text = "\n".join(lines[1:-1])
                if text.lstrip().lower().startswith("json"):
                    text = text.split("\n", 1)[-1]

        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < start:
            raise ActionParseError("model output does not contain a JSON object")

        try:
            payload: Any = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ActionParseError(f"invalid action JSON: {exc.msg}") from exc

        if not isinstance(payload, dict):
            raise ActionParseError("action JSON must be an object")

        name = payload.get("tool", payload.get("name", payload.get("action")))
        arguments = payload.get("arguments", payload.get("args", {}))
        if not isinstance(name, str) or not name.strip():
            raise ActionParseError("action JSON must contain a non-empty tool name")
        if not isinstance(arguments, dict):
            raise ActionParseError("action arguments must be a JSON object")

        return Action(name=name.strip(), arguments=arguments, raw_text=completion.text)
