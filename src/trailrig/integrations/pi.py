"""Helpers for running Pi as an external TrailRig harness."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

PI_PACKAGE = "@earendil-works/pi-coding-agent"
PI_PINNED_VERSION = "1.5.2"


def project_root() -> Path:
    """Return the repository root when running from a source checkout."""
    return Path(__file__).resolve().parents[3]


def locate_pi_cli() -> tuple[str, ...]:
    """Locate the pinned local Pi checkout, then fall back to `pi` on PATH."""
    local_js = (
        project_root()
        / ".tools"
        / "pi"
        / "node_modules"
        / "@earendil-works"
        / "pi-coding-agent"
        / "dist"
        / "bundle"
        / "cli.js"
    )
    node = shutil.which("node")
    if local_js.exists() and node:
        return (node, str(local_js))
    executable = shutil.which("pi")
    if executable:
        return (executable,)
    raise FileNotFoundError(
        f"Pi is not installed. Run: npm install --prefix .tools/pi --ignore-scripts "
        f"{PI_PACKAGE}@{PI_PINNED_VERSION}"
    )


def write_pi_models(
    agent_dir: Path,
    *,
    gateway_url: str,
    model: str,
    temperature: float | None = None,
) -> Path:
    """Write an isolated Pi model profile for the TrailRig gateway."""
    agent_dir.mkdir(parents=True, exist_ok=True)
    models_path = agent_dir / "models.json"
    model_config: dict[str, object] = {
        "id": model,
        "name": "TrailRig model",
        "input": ["text"],
        "reasoning": False,
        "contextWindow": 32768,
        "maxTokens": 4096,
        "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0,
        },
    }
    if temperature is not None:
        model_config["samplingParams"] = {"temperature": temperature}
    payload = {
        "$schema": "https://pi.dev/schemas/models.schema.json",
        "providers": {
            "trailrig": {
                "name": "TrailRig Gateway",
                "baseUrl": gateway_url,
                "api": "openai-completions",
                "apiKey": "$OPENAI_API_KEY",
                "authHeader": True,
                "headers": {
                    "X-TrailRig-Session-ID": "$TRAILRIG_SESSION_ID",
                },
                "compat": {
                    "supportsDeveloperRole": False,
                    "supportsStrictMode": False,
                },
                "models": [model_config],
            }
        },
    }
    models_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return models_path
