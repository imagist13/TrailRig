"""Create local SwanLab comparison runs from saved HumanEval trajectories."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from trailrig.tracking.swanlab_sink import SwanLabMetricsSink

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "runs" / "swanlab-local"

RUNS = {
    "human-eval-test": {
        "project": "TrailRig-HumanEval-Test",
        "runs": {
            "base-3tasks": ROOT
            / "runs"
            / "trailrig-20261201-151040-1ce3c3"
            / "distributed"
            / "harness_runs.jsonl",
            "adapter-step2-3tasks": ROOT
            / "runs"
            / "trailrig-20261201-151150-d7c73f"
            / "distributed"
            / "harness_runs.jsonl",
        },
    },
    "human-eval-task010": {
        "project": "TrailRig-HumanEval-Task010",
        "runs": {
            "base-8attempts": ROOT
            / "runs"
            / "trailrig-20261201-151526-dc7bad"
            / "distributed"
            / "harness_runs.jsonl",
            "adapter-step2-8attempts": ROOT
            / "runs"
            / "trailrig-20261201-151821-664d0d"
            / "distributed"
            / "harness_runs.jsonl",
        },
    },
}


def load_metrics(path: Path) -> tuple[dict[str, float], dict[str, float]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["task"]["id"]].append(row)
    task_metrics = {
        f"task/{task_id}/success_rate": sum(bool(row["success"]) for row in group) / len(group)
        for task_id, group in grouped.items()
    }
    total_calls = sum(len(row["exchanges"]) for row in rows)
    total_tokens = sum(
        len(exchange["response"]["completion"]["response_token_ids"])
        for row in rows
        for exchange in row["exchanges"]
    )
    summary = {
        "eval/success_rate": sum(bool(row["success"]) for row in rows) / len(rows),
        "eval/attempts": len(rows),
        "eval/mean_model_calls": total_calls / len(rows),
        "eval/mean_response_tokens": total_tokens / len(rows),
    }
    return summary, task_metrics


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for group, spec in RUNS.items():
        for name, path in spec["runs"].items():
            summary, task_metrics = load_metrics(path)
            sink = SwanLabMetricsSink(
                project=spec["project"],
                name=name,
                mode="local",
                log_dir=LOG_DIR,
                group=group,
                tags=["humaneval", "pi", "comparison"],
                config={"run_name": name, "source": str(path)},
            )
            sink.log({**summary, **task_metrics}, step=0)
            sink.finish()
    print(LOG_DIR)


if __name__ == "__main__":
    main()
