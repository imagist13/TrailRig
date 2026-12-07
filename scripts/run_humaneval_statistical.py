"""Run the pre-registered Pi HumanEval held-out experiment.

Without ``--execute`` this script only validates and seals the protocol, prints
the exact Go-backed command plan, and starts no model or sandbox processes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "configs" / "pi_humaneval_heldout_v1.json"
DEFAULT_STATE_DIR = ROOT / "experiments" / "pi-humaneval-heldout-v1"
MANIFEST_NAME = "manifest.json"

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from trailrig.control.go_distributed import run_go_distributed  # noqa: E402
from trailrig.errors import ConfigurationError  # noqa: E402
from trailrig.experiments.protocol import (  # noqa: E402
    HeldoutProtocol,
    analyze_heldout,
    command_plan,
    load_go_harness_runs,
    load_heldout_protocol,
    protocol_fingerprint,
    seal_protocol,
)


def load_manifest(protocol: HeldoutProtocol, state_dir: Path) -> dict[str, Any]:
    path = state_dir / MANIFEST_NAME
    if not path.exists():
        return {
            "protocol_id": protocol.protocol_id,
            "protocol_fingerprint": protocol_fingerprint(protocol),
            "training": {},
            "evaluations": {},
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ConfigurationError("experiment manifest root must be an object")
    if payload.get("protocol_fingerprint") != protocol_fingerprint(protocol):
        raise ConfigurationError("experiment manifest belongs to a different protocol")
    return payload


def save_manifest(manifest: dict[str, Any], state_dir: Path) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / MANIFEST_NAME
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def train_seed(
    protocol: HeldoutProtocol,
    state_dir: Path,
    manifest: dict[str, Any],
    seed: int,
) -> str:
    existing = manifest["training"].get(str(seed))
    if existing:
        return str(existing["checkpoint"])
    payload = run_go_distributed(
        config_path=protocol.config_file,
        workers=protocol.workers,
        max_tasks=len(protocol.train.task_ids),
        split=protocol.train.split,
        timeout_seconds=3600,
        train=True,
        task_id=None,
        group_size=protocol.group_size,
        steps=protocol.steps,
        save_every=protocol.save_every,
        seed=seed,
        output_dir=state_dir / "runs",
        run_name=f"{protocol.protocol_id}-train-{seed}",
    )
    checkpoints = payload.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ConfigurationError(f"seed {seed} training produced no checkpoint")
    checkpoint = str(checkpoints[-1]["path"])
    manifest["training"][str(seed)] = {
        "run_dir": payload["run_dir"],
        "checkpoint": checkpoint,
        "summary": payload,
    }
    save_manifest(manifest, state_dir)
    return checkpoint


def evaluate(
    protocol: HeldoutProtocol,
    state_dir: Path,
    manifest: dict[str, Any],
    name: str,
    model_path: str | None,
) -> Path:
    existing = manifest["evaluations"].get(name)
    if existing:
        if existing.get("model_path") != model_path:
            raise ConfigurationError(f"manifest evaluation {name} used a different model path")
        return Path(existing["run_dir"])
    payload = run_go_distributed(
        config_path=protocol.config_file,
        workers=protocol.workers,
        max_tasks=len(protocol.evaluation.task_ids),
        split=protocol.evaluation.split,
        timeout_seconds=3600,
        train=False,
        model_path=model_path,
        task_id=None,
        group_size=protocol.group_size,
        output_dir=state_dir / "runs",
        run_name=f"{protocol.protocol_id}-{name}",
    )
    run_dir = Path(payload["run_dir"]).resolve()
    # Fail now, before later seed runs, if the evaluator did not emit exactly
    # the frozen task set with the declared group size.
    runs = load_go_harness_runs(run_dir)
    expected = set(protocol.evaluation.task_ids)
    actual = {run.task.id for run in runs}
    if actual != expected:
        raise ConfigurationError(
            f"evaluation {name} task set mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    manifest["evaluations"][name] = {
        "run_dir": str(run_dir),
        "model_path": model_path,
        "summary": payload,
    }
    save_manifest(manifest, state_dir)
    return run_dir


def execute(protocol: HeldoutProtocol, state_dir: Path) -> dict[str, Any]:
    if sys.platform != "linux":
        raise ConfigurationError("--execute requires Linux for the Go sandbox runtime")
    seal_protocol(protocol, state_dir)
    manifest = load_manifest(protocol, state_dir)
    evaluate(protocol, state_dir, manifest, "base", None)
    for seed in protocol.seeds:
        checkpoint = train_seed(protocol, state_dir, manifest, seed)
        evaluate(protocol, state_dir, manifest, f"seed-{seed}", checkpoint)
    runs_by_model = {
        label: load_go_harness_runs(Path(manifest["evaluations"][label]["run_dir"]))
        for label in protocol.model_labels
    }
    analysis = analyze_heldout(protocol, runs_by_model)
    (state_dir / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return analysis


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a frozen held-out protocol. Model execution is disabled "
            "unless --execute is supplied."
        )
    )
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run base, training seeds and adapter evaluations (uses PyTRIO budget)",
    )
    args = parser.parse_args(argv)

    protocol = load_heldout_protocol(args.protocol.resolve())
    state_dir = args.state_dir.resolve()
    lock = seal_protocol(protocol, state_dir)
    if not args.execute:
        print(
            json.dumps(
                {
                    "execution": "dry-run",
                    "protocol_id": protocol.protocol_id,
                    "protocol_fingerprint": lock["fingerprint"],
                    "tasks": {
                        "train": len(protocol.train.task_ids),
                        "evaluation": len(protocol.evaluation.task_ids),
                    },
                    "expected_total_episodes": protocol.expected_total_episodes,
                    "budget_approval_required": True,
                    "commands": command_plan(protocol, state_dir),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    print(json.dumps(execute(protocol, state_dir), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
