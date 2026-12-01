"""Generate a disjoint HumanEval+ statistical evaluation split."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

TRAIN_IDS = {0, 1}
TEST_IDS = set(range(12, 28))


def fetch_rows() -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "dataset": "evalplus/humanevalplus",
            "config": "default",
            "split": "test",
            "offset": 0,
            "length": max(TRAIN_IDS | TEST_IDS) + 1,
        }
    )
    with urllib.request.urlopen(
        f"https://datasets-server.huggingface.co/rows?{params}",
        timeout=60,
    ) as response:
        payload = json.load(response)
    return [entry["row"] for entry in payload["rows"]]


def main() -> None:
    tasks = []
    for row in fetch_rows():
        task_number = int(str(row["task_id"]).split("/")[-1])
        if task_number in TRAIN_IDS:
            split = "train"
        elif task_number in TEST_IDS:
            split = "test"
        else:
            continue
        prompt = str(row["prompt"]).rstrip()
        tasks.append(
            {
                "id": f"humaneval-plus-{task_number:03d}",
                "instruction": (
                    "Implement the following HumanEval function in solution.py. "
                    "Use the write tool and create a complete Python file with all "
                    "required imports and the function implementation. Do not include "
                    "tests or Markdown fences. Hidden enhanced tests will import from "
                    f"solution.py.\n\n{prompt}\n\nWhen finished, reply with done."
                ),
                "payload": {
                    "verification": {
                        "entry_point": row["entry_point"],
                        "test": row["test"],
                    }
                },
                "metadata": {
                    "split": split,
                    "family": "humaneval_plus",
                    "benchmark": "evalplus/humanevalplus",
                },
            }
        )
    output = Path("tasks/humaneval_plus_stats.json")
    output.write_text(
        json.dumps({"tasks": tasks}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(tasks)} tasks to {output}")


if __name__ == "__main__":
    main()
