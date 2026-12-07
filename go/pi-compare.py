"""Summarize base vs adapter Pi runs produced by the Go static-shard path."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load(run_name: str) -> dict[str, dict[str, object]]:
    root = REPO / "runs" / run_name / "go-distributed" / "agent-results"
    per_task: dict[str, dict[str, object]] = {}
    for path in sorted(root.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        task_id = run["task"]["id"]
        entry = per_task.setdefault(task_id, {"samples": 0, "success": 0, "rewards": []})
        entry["samples"] = int(entry["samples"]) + 1
        entry["success"] = int(entry["success"]) + (1 if run.get("success") else 0)
        rewards = entry["rewards"]
        assert isinstance(rewards, list)
        rewards.append(float(run.get("total_reward") or 0.0))
    return per_task


def main() -> int:
    names = sys.argv[1:] or ["pi-go-base-2", "pi-go-adapter-1"]
    tables = {name: load(name) for name in names}
    task_ids = sorted({task for table in tables.values() for task in table})
    header = ["task"]
    for name in names:
        header.extend([f"{name} ok", f"{name} reward"])
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] * len(header)) + "|")
    for task_id in task_ids:
        cells = [task_id]
        for name in names:
            entry = tables[name].get(task_id)
            if not entry:
                cells.extend(["-", "-"])
                continue
            rewards = entry["rewards"]
            assert isinstance(rewards, list)
            mean = sum(rewards) / len(rewards)
            cells.extend([f"{entry['success']}/{entry['samples']}", f"{mean:.2f}"])
        print("| " + " | ".join(cells) + " |")
    totals = []
    for name in names:
        table = tables[name]
        samples = sum(int(e["samples"]) for e in table.values())
        success = sum(int(e["success"]) for e in table.values())
        totals.append(f"{name}: {success}/{samples}")
    print("\n" + ", ".join(totals))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
