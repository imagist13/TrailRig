"""Generate a small HumanEval pilot split from the Hugging Face dataset API."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

SPLITS = {
    0: "train",
    1: "train",
    2: "dev",
    3: "train",
    4: "train",
    5: "train",
    6: "dev",
    7: "dev",
    8: "test",
    9: "train",
    10: "test",
    11: "test",
}


def fetch_rows() -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "dataset": "openai/openai_humaneval",
            "config": "openai_humaneval",
            "split": "test",
            "offset": 0,
            "length": max(SPLITS) + 1,
        }
    )
    with urllib.request.urlopen(
        f"https://datasets-server.huggingface.co/rows?{params}",
        timeout=60,
    ) as response:
        payload = json.load(response)
    return [entry["row"] for entry in payload["rows"]]


def main() -> None:
    rows = fetch_rows()
    tasks = []
    for row in rows:
        task_number = int(str(row["task_id"]).split("/")[-1])
        if task_number not in SPLITS:
            continue
        prompt = str(row["prompt"]).rstrip()
        tasks.append(
            {
                "id": f"humaneval-{task_number:03d}",
                "instruction": (
                    "Implement the following HumanEval function in solution.py. "
                    "Use the write tool and create a complete Python file with the "
                    "required imports and function implementation. Do not include "
                    "tests or Markdown fences. Hidden tests will import from solution.py.\n\n"
                    f"{prompt}\n\nWhen finished, reply with done."
                ),
                "payload": {
                    "verification": {
                        "entry_point": row["entry_point"],
                        "test": row["test"],
                    }
                },
                "metadata": {
                    "split": SPLITS[task_number],
                    "family": "humaneval",
                    "benchmark": "openai/openai_humaneval",
                },
            }
        )
    output = Path("tasks/humaneval_pilot.json")
    output.write_text(
        json.dumps({"tasks": tasks}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(tasks)} tasks to {output}")


if __name__ == "__main__":
    main()
