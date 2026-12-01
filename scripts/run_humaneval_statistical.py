"""Run a resumable multi-seed HumanEval comparison and bootstrap CI."""

from __future__ import annotations

import json
import random
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "pi_humaneval_stats.json"
STATE_DIR = ROOT / "experiments" / "humaneval_statistical"
MANIFEST = STATE_DIR / "manifest.json"
SEEDS = (42, 43, 44)
WORKERS = 4


def run(command: list[str]) -> str:
    print("CMD", " ".join(command), flush=True)
    process = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    if process.stdout:
        print(process.stdout, end="", flush=True)
    if process.stderr:
        print(process.stderr, end="", file=sys.stderr, flush=True)
    if process.returncode != 0:
        raise RuntimeError(f"command failed ({process.returncode}): {' '.join(command)}")
    return process.stdout


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"seeds": {}, "evaluations": {}}


def save_manifest(manifest: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def train_seed(manifest: dict, seed: int) -> str:
    existing = manifest["seeds"].get(str(seed))
    if existing:
        return existing["checkpoint"]
    output = run(
        [
            sys.executable,
            "-m",
            "trailrig",
            "external-train",
            "--config",
            str(CONFIG),
            "--split",
            "train",
            "--max-tasks",
            "2",
            "--steps",
            "2",
            "--save-every",
            "1",
            "--seed",
            str(seed),
        ]
    )
    start = output.rfind("\n{")
    payload = json.loads(output[start + 1 :] if start >= 0 else output)
    checkpoint = payload["checkpoints"][-1]["path"]
    manifest["seeds"][str(seed)] = {
        "run_dir": payload["run_dir"],
        "checkpoint": checkpoint,
    }
    save_manifest(manifest)
    return checkpoint


def evaluate(manifest: dict, name: str, model_path: str | None) -> str:
    existing = manifest["evaluations"].get(name)
    if existing:
        return existing["run_dir"]
    command = [
        sys.executable,
        "-m",
        "trailrig",
        "distributed-smoke",
        "--config",
        str(CONFIG),
        "--workers",
        str(WORKERS),
        "--max-tasks",
        "16",
        "--split",
        "test",
        "--group-size",
        "4",
        "--timeout-seconds",
        "3600",
        "--no-train",
    ]
    if model_path:
        command.extend(["--model-path", model_path])
    output = run(command)
    start = output.rfind("\n{")
    payload = json.loads(output[start + 1 :] if start >= 0 else output)
    manifest["evaluations"][name] = {
        "run_dir": payload["run_dir"],
        "summary": payload["rollout"],
        "model_path": model_path,
    }
    save_manifest(manifest)
    return payload["run_dir"]


def task_rates(run_dir: str) -> dict[str, float]:
    path = Path(run_dir) / "distributed" / "harness_runs.jsonl"
    grouped: dict[str, list[bool]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        grouped.setdefault(row["task"]["id"], []).append(bool(row["success"]))
    return {task: sum(values) / len(values) for task, values in grouped.items()}


def bootstrap_ci(values: list[float], *, samples: int = 20_000) -> tuple[float, float]:
    rng = random.Random(12345)
    means = []
    for _ in range(samples):
        draw = [values[rng.randrange(len(values))] for _ in values]
        means.append(statistics.mean(draw))
    means.sort()
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def analyze(manifest: dict) -> dict:
    base = task_rates(manifest["evaluations"]["base"]["run_dir"])
    adapter_runs = [
        task_rates(value["run_dir"])
        for key, value in manifest["evaluations"].items()
        if key.startswith("seed-")
    ]
    tasks = sorted(base)
    differences = []
    per_task = {}
    for task in tasks:
        adapter_rate = statistics.mean(run[task] for run in adapter_runs)
        difference = adapter_rate - base[task]
        differences.append(difference)
        per_task[task] = {
            "base": base[task],
            "adapter_mean": adapter_rate,
            "difference": difference,
        }
    ci_low, ci_high = bootstrap_ci(differences)
    result = {
        "test_tasks": len(tasks),
        "attempts_per_task": 4,
        "adapter_seeds": len(adapter_runs),
        "base_mean_task_rate": statistics.mean(base.values()),
        "adapter_mean_task_rate": statistics.mean(
            value["adapter_mean"] for value in per_task.values()
        ),
        "mean_paired_difference": statistics.mean(differences),
        "bootstrap_95_ci": [ci_low, ci_high],
        "significant_at_0_05": ci_low > 0,
        "per_task": per_task,
    }
    (STATE_DIR / "analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    evaluate(manifest, "base", None)
    for seed in SEEDS:
        checkpoint = train_seed(manifest, seed)
        evaluate(manifest, f"seed-{seed}", checkpoint)
    result = analyze(manifest)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
