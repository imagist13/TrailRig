"""Verify the Docker-less eval sandbox on Linux (run as root in WSL).

Checks:
  1. ``network: none`` blocks a connection to a host listener.
  2. ``network: host`` allows the same connection.
  3. The workspace is mounted read-only inside the sandbox.
  4. A real HumanEval grader passes a correct solution and fails a wrong one.
"""

from __future__ import annotations

import http.server
import json
import sys
import tempfile
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from trailrig.external.rewards import SandboxHumanEvalReward  # noqa: E402
from trailrig.external.sandbox_eval import run_eval_in_sandbox  # noqa: E402

SANDBOX = str(REPO / "go" / "bin" / "trailrig-sandbox")
RESULTS: list[tuple[str, bool, str]] = []


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, condition, detail))
    state = "PASS" if condition else "FAIL"
    print(f"{state} {name}" + (f" ({detail})" if detail else ""))


def run_probe(
    workspace: Path,
    source: str,
    *,
    network: str,
    name: str = "probe.py",
) -> int:
    grader = workspace / name
    grader.write_text(source, encoding="utf-8")
    completed = run_eval_in_sandbox(
        sandbox_binary=SANDBOX,
        workspace=workspace,
        grader_path=grader,
        timeout_seconds=30,
        network=network,
    )
    return completed.returncode


def main() -> int:
    server = http.server.HTTPServer(("127.0.0.1", 0), Quiet)
    port = server.server_port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"host listener on 127.0.0.1:{port}")

    with tempfile.TemporaryDirectory(prefix="trailrig-sandbox-check-") as temp:
        workspace = Path(temp) / "workspace"
        workspace.mkdir()
        net_probe = f"""import socket
import sys

sock = socket.socket()
sock.settimeout(4)
try:
    sock.connect(("127.0.0.1", {port}))
except OSError:
    sys.exit(3)
finally:
    sock.close()
sys.exit(0)
"""
        blocked = run_probe(workspace, net_probe, network="none", name="net_probe.py")
        check("network=none blocks host access", blocked == 3, f"exit={blocked}")

        allowed = run_probe(workspace, net_probe, network="host", name="net_probe.py")
        check("network=host reaches the host listener", allowed == 0, f"exit={allowed}")

        read_only_probe = """from pathlib import Path

try:
    Path("/workspace/probe.txt").write_text("x")
except OSError:
    raise SystemExit(4)
raise SystemExit(0)
"""
        read_only = run_probe(workspace, read_only_probe, network="none", name="ro_probe.py")
        check("workspace is read-only", read_only == 4, f"exit={read_only}")

        task = json.loads((REPO / "tasks" / "humaneval_pilot.json").read_text(encoding="utf-8"))[
            "tasks"
        ][0]
        verification = task["payload"]["verification"]
        reward = SandboxHumanEvalReward(SANDBOX, timeout_seconds=30)
        solution = workspace / "solution.py"
        grader = workspace / ".trailrig_grade.py"

        solution.write_text(
            "from typing import List\n\n"
            "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
            "    for i, left in enumerate(numbers):\n"
            "        for right in numbers[i + 1:]:\n"
            "            if abs(left - right) < threshold:\n"
            "                return True\n"
            "    return False\n",
            encoding="utf-8",
        )
        grader.write_text(
            reward._grader_source(solution, verification["entry_point"], verification["test"]),
            encoding="utf-8",
        )
        good = reward._run_grader(grader, workspace)
        check(
            "HumanEval grader passes a correct solution",
            good.returncode == 0,
            f"exit={good.returncode}",
        )

        solution.write_text(
            "from typing import List\n\n"
            "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
            "    return False\n",
            encoding="utf-8",
        )
        wrong = reward._run_grader(grader, workspace)
        check(
            "HumanEval grader fails a wrong solution",
            wrong.returncode != 0,
            f"exit={wrong.returncode}",
        )

    server.shutdown()

    failures = [name for name, passed, _ in RESULTS if not passed]
    print(f"\n{len(RESULTS) - len(failures)}/{len(RESULTS)} checks passed")
    if failures:
        print("failed: " + ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
