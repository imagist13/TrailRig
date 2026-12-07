"""Generate the larger, disjoint HumanEval statistical evaluation split."""

from __future__ import annotations

import gzip
import json
import urllib.parse
import urllib.request
from pathlib import Path

TRAIN_IDS = set(range(0, 6))
TEST_IDS = set(range(12, 28))


def fetch_rows() -> list[dict]:
    try:
        return _fetch_github_rows()
    except OSError:
        return _fetch_huggingface_rows()


def _fetch_github_rows() -> list[dict]:
    url = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = gzip.decompress(response.read()).decode("utf-8")
    return [json.loads(line) for line in payload.splitlines() if line.strip()]


def _fetch_huggingface_rows() -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "dataset": "openai/openai_humaneval",
            "config": "openai_humaneval",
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
                    "split": split,
                    "family": "humaneval",
                    "benchmark": "openai/openai_humaneval",
                },
            }
        )
    output = Path("tasks/humaneval_stats.json")
    output.write_text(
        json.dumps({"tasks": tasks}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(tasks)} tasks to {output}")


if __name__ == "__main__":
    main()
