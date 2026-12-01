"""Run Pi 1.5.2 headlessly through the TrailRig model gateway."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from trailrig.integrations.pi import locate_pi_cli, write_pi_models


def main() -> int:
    workspace = Path(os.environ["TRAILRIG_WORKSPACE"]).resolve()
    gateway_url = os.environ["OPENAI_BASE_URL"]
    model = os.environ["TRAILRIG_MODEL"]
    task_instruction = os.environ["TRAILRIG_TASK_INSTRUCTION"]
    result_file = Path(os.environ["TRAILRIG_RESULT_FILE"])
    agent_dir = workspace / ".trailrig-pi-agent"
    temperature_value = os.environ.get("TRAILRIG_PI_TEMPERATURE")
    temperature = float(temperature_value) if temperature_value else None
    write_pi_models(
        agent_dir,
        gateway_url=gateway_url,
        model=model,
        temperature=temperature,
    )

    command = [
        *locate_pi_cli(),
        "--provider",
        "trailrig",
        "--model",
        model,
        "--thinking",
        "off",
        "--tools",
        os.environ.get("TRAILRIG_PI_TOOLS", "read,write,ls"),
        "--no-session",
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--no-mcp",
        "--offline",
        "--print",
        task_instruction,
    ]
    env = os.environ.copy()
    env.update(
        {
            "PI_CODING_AGENT_DIR": str(agent_dir),
            "PI_OFFLINE": "1",
            "PI_TELEMETRY": "0",
        }
    )
    process = subprocess.run(
        command,
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if process.stdout:
        sys.stdout.write(process.stdout)
    if process.stderr:
        sys.stderr.write(process.stderr)
    result_file.write_text(
        json.dumps(
            {
                "pi_exit_code": process.returncode,
                "pi_stdout": process.stdout,
                "pi_stderr": process.stderr,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())
