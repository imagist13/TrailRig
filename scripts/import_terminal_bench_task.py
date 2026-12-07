"""Import one official Terminal-Bench task into TrailRig's task format."""

from __future__ import annotations

import json
import textwrap
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK_NAME = "deterministic-tarball"
BASE_URL = (
    "https://raw.githubusercontent.com/laude-institute/terminal-bench/"
    f"main/original-tasks/{TASK_NAME}"
)

VISIBLE_TESTS = """\
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

APP = Path("/workspace")
OUT = APP / "release.tar.zst"


def _build(epoch: str) -> str:
    env = os.environ.copy()
    env["SOURCE_DATE_EPOCH"] = epoch
    subprocess.run([str(APP / "build.sh")], cwd=APP, env=env, check=True)
    return hashlib.sha256(OUT.read_bytes()).hexdigest()


def test_build_entrypoint() -> None:
    assert (APP / "src").is_dir()
    assert (APP / "build.sh").is_file()
    assert os.access(APP / "build.sh", os.X_OK)


def test_reproducible_with_fixed_epoch() -> None:
    first = _build("1234567890")
    second = _build("1234567890")
    assert first == second


def test_sensitive_and_cache_files_are_excluded() -> None:
    _build("1234567890")
    listing = subprocess.run(
        ["zstdcat", str(OUT)],
        check=True,
        capture_output=True,
    ).stdout
    for forbidden in (b".git/", b"node_modules/", b"private.key", b"db.conf"):
        assert forbidden not in listing
"""


def fetch(relative: str) -> str:
    with urllib.request.urlopen(f"{BASE_URL}/{relative}", timeout=60) as response:
        return response.read().decode("utf-8")


def extract_instruction(task_yaml: str) -> str:
    lines = task_yaml.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith("instruction:"))
    block: list[str] = []
    for line in lines[start + 1 :]:
        if line and not line.startswith((" ", "\t")):
            break
        block.append(line[2:] if line.startswith("  ") else line)
    return textwrap.dedent("\n".join(block)).strip()


def main() -> None:
    task_yaml = fetch("task.yaml")
    setup = fetch("setup_source_tree.sh").replace("/app", "/workspace")
    hidden_test = fetch("tests/test_outputs.py").replace("/app", "/workspace")
    instruction = extract_instruction(task_yaml).replace("/app", "/workspace")
    instruction = (
        "This is the hard Terminal-Bench `deterministic-tarball` pilot. "
        "First run `bash .trailrig/setup_terminal_task.sh` to create the source "
        "tree. Then use bash to inspect it and run `python -m pytest -q "
        "visible_tests.py` after each repair. Implement `/workspace/build.sh` "
        "and produce `/workspace/release.tar.zst`.\n\n" + instruction
    )
    task = {
        "id": "tb-deterministic-tarball",
        "instruction": instruction,
        "payload": {
            "harness_files": {
                "/workspace/.trailrig/setup_terminal_task.sh": setup,
                "/workspace/visible_tests.py": VISIBLE_TESTS,
            },
            "verification": {"test": hidden_test, "files": {}},
        },
        "metadata": {
            "split": "train",
            "benchmark": "terminal-bench",
            "source_task": TASK_NAME,
            "source_url": f"https://github.com/laude-institute/terminal-bench/tree/main/original-tasks/{TASK_NAME}",
            "source_license": "Apache-2.0",
            "difficulty": "medium",
            "category": "reproducible-builds",
            "iteration_features": ["bash", "edit", "public_tests", "hidden_tests"],
        },
    }
    output = ROOT / "tasks" / "terminal_bench_deterministic_tarball.json"
    output.write_text(
        json.dumps({"tasks": [task]}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
