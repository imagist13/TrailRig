"""Smoke real Claude Code/Codex binaries against a local fake Gateway.

No external model is called and no API account is used: the Gateway serves a
deterministic text completion locally. This verifies CLI protocol wiring.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from trailrig.contracts import Completion, stable_text_tokens  # noqa: E402
from trailrig.gateway.contracts import (  # noqa: E402
    ChatCompletionRequest,
    GatewayCompletion,
)
from trailrig.gateway.server import ModelGateway  # noqa: E402


class _TextBackend:
    model_version = "trailrig-cli-smoke-v1"

    def complete(
        self,
        request: ChatCompletionRequest,
        *,
        session_id: str = "default",
    ) -> GatewayCompletion:
        del session_id
        prompt = "\n".join(str(message.get("content", "")) for message in request.messages)
        text = "done"
        response_tokens = stable_text_tokens(text)
        return GatewayCompletion(
            completion=Completion(
                text=text,
                prompt_token_ids=stable_text_tokens(prompt),
                response_token_ids=response_tokens,
                response_logprobs=tuple(-0.01 for _ in response_tokens),
                finish_reason="stop",
                usage={"response_tokens": 1},
            )
        )


def _environment(**updates: str) -> dict[str, str]:
    env = dict(os.environ)
    env.update(updates)
    return env


def _run_cli(
    name: str,
    command: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    timeout: float,
) -> dict[str, Any]:
    try:
        process = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{name} timed out after {timeout:g}s") from exc
    if process.returncode != 0:
        raise RuntimeError(
            f"{name} exited {process.returncode}\n"
            f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}"
        )
    output = process.stdout.strip()
    if "done" not in output.lower():
        raise RuntimeError(f"{name} did not return the Gateway completion: {output!r}")
    return {"harness": name, "returncode": process.returncode, "output": output}


def smoke_claude(gateway: ModelGateway, root: Path, timeout: float) -> dict[str, Any]:
    executable = shutil.which("claude")
    if executable is None:
        raise RuntimeError("claude CLI is not on PATH")
    session_id = "claude-" + uuid.uuid4().hex
    workdir = root / "claude-work"
    config_dir = root / "claude-config"
    workdir.mkdir()
    config_dir.mkdir()
    gateway.begin_session(session_id, "cli-smoke", "cli-smoke")
    command = [
        executable,
        "--bare",
        "-p",
        "Reply with exactly the word done. Do not call tools.",
        "--max-turns",
        "1",
        "--output-format",
        "json",
        "--max-budget-usd",
        "0.01",
    ]
    result = _run_cli(
        "claude",
        command,
        env=_environment(
            ANTHROPIC_BASE_URL=gateway.root_url,
            ANTHROPIC_API_KEY=session_id,
            ANTHROPIC_MODEL="trailrig-cli-smoke-v1",
            CLAUDE_CONFIG_DIR=str(config_dir),
            CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
            CLAUDE_CODE_DISABLE_TERMINAL_TITLE="1",
            DISABLE_AUTOUPDATER="1",
            DISABLE_ERROR_REPORTING="1",
            DISABLE_TELEMETRY="1",
        ),
        cwd=workdir,
        timeout=timeout,
    )
    result["captured_exchanges"] = len(gateway.exchanges(session_id))
    gateway.end_session(session_id)
    return result


def smoke_codex(
    gateway: ModelGateway,
    root: Path,
    timeout: float,
    *,
    wire_api: str,
) -> dict[str, Any]:
    executable = shutil.which("codex")
    if executable is None:
        raise RuntimeError("codex CLI is not on PATH")
    session_id = "codex-" + uuid.uuid4().hex
    codex_home = root / "codex-home"
    workdir = root / "codex-work"
    codex_home.mkdir()
    workdir.mkdir()
    config = (
        'model = "trailrig-cli-smoke-v1"\n'
        'model_provider = "trailrig"\n'
        'approval_policy = "never"\n'
        'sandbox_mode = "read-only"\n'
        "\n[model_providers.trailrig]\n"
        'name = "TrailRig Smoke"\n'
        f"base_url = {json.dumps(gateway.base_url)}\n"
        'env_key = "TRAILRIG_SESSION_ID"\n'
        f"wire_api = {json.dumps(wire_api)}\n"
    )
    (codex_home / "config.toml").write_text(config, encoding="utf-8")
    gateway.begin_session(session_id, "cli-smoke", "cli-smoke")
    command = [
        executable,
        "exec",
        "--skip-git-repo-check",
        "--ephemeral",
        "-C",
        str(workdir),
        "Reply with exactly the word done. Do not call tools.",
    ]
    result = _run_cli(
        "codex",
        command,
        env=_environment(
            CODEX_HOME=str(codex_home),
            TRAILRIG_SESSION_ID=session_id,
        ),
        cwd=workdir,
        timeout=timeout,
    )
    result["wire_api"] = wire_api
    result["captured_exchanges"] = len(gateway.exchanges(session_id))
    gateway.end_session(session_id)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--harness",
        choices=("claude", "codex", "all"),
        default="all",
    )
    parser.add_argument(
        "--codex-wire-api",
        choices=("chat", "responses"),
        default="responses",
    )
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args(argv)

    results = []
    with tempfile.TemporaryDirectory(prefix="trailrig-cli-smoke-") as temporary:
        root = Path(temporary)
        with ModelGateway(_TextBackend(), max_turns=4) as gateway:
            if args.harness in ("claude", "all"):
                results.append(smoke_claude(gateway, root, args.timeout))
            if args.harness in ("codex", "all"):
                results.append(
                    smoke_codex(
                        gateway,
                        root,
                        args.timeout,
                        wire_api=args.codex_wire_api,
                    )
                )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
