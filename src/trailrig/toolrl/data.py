"""ToolRL rlla_4k data preparation and loading."""

from __future__ import annotations

import json
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RAW_URL = (
    "https://raw.githubusercontent.com/qiancheng0/ToolRL/main/dataset/rlla_4k_raw/rlla_rl.json"
)
EXCLUDE_URL = (
    "https://raw.githubusercontent.com/datawhalechina/agentic-rl-lab/main/"
    "experiments/toolrl/test_exclude.json"
)
SPLIT_SEED = 31415
TEST_RATIO = 0.02


@dataclass(frozen=True, slots=True)
class ToolExample:
    id: str
    instruction: str
    input: str
    ground_truth: str
    has_tool_call: bool


def _download(url: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    path.write_bytes(data)


def _parse_calls(output: str) -> list[dict[str, Any]]:
    if "<tool_call>" not in output or "</tool_call>" not in output:
        return []
    block = output.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip()
    calls = [json.loads(line) for line in block.splitlines() if line.strip()]
    if not all(
        isinstance(call, dict)
        and isinstance(call.get("name"), str)
        and isinstance(call.get("parameters"), dict)
        for call in calls
    ):
        raise ValueError("invalid ToolRL ground-truth call")
    return calls


def _valid_ground_truth(output: str) -> bool:
    if "<tool_call>" in output:
        try:
            _parse_calls(output)
        except (json.JSONDecodeError, ValueError):
            return False
    return "<tool_call>" in output or "<response>" in output


def prepare_toolrl_data(output_dir: Path, *, seed: int = SPLIT_SEED) -> dict[str, int]:
    raw_path = output_dir / "raw" / "rlla_rl.json"
    exclude_path = output_dir / "test_exclude.json"
    _download(RAW_URL, raw_path)
    _download(EXCLUDE_URL, exclude_path)
    records = json.loads(raw_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("ToolRL raw dataset must be a JSON list")

    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        instruction = str(record.get("instruction") or "").strip()
        user_input = str(record.get("input") or "").strip()
        output = str(record.get("output") or "").strip()
        if not instruction or not user_input or not output or not _valid_ground_truth(output):
            continue
        rows.append(
            {
                "id": str(index),
                "instruction": instruction,
                "input": user_input,
                "ground_truth": output,
                "has_tool_call": "<tool_call>" in output,
            }
        )

    random.Random(seed).shuffle(rows)
    test_count = max(1, int(len(rows) * TEST_RATIO))
    test_rows = rows[:test_count]
    train_rows = rows[test_count:]
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "train.jsonl", train_rows)
    _write_jsonl(output_dir / "test.jsonl", test_rows)
    return {
        "raw": len(records),
        "valid": len(rows),
        "train": len(train_rows),
        "test": len(test_rows),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_examples(path: Path) -> list[ToolExample]:
    examples = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            examples.append(
                ToolExample(
                    id=str(row["id"]),
                    instruction=str(row["instruction"]),
                    input=str(row["input"]),
                    ground_truth=str(row["ground_truth"]),
                    has_tool_call=bool(row["has_tool_call"]),
                )
            )
    return examples
