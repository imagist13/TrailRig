"""Tests for the Python agent sidecar used by Go sandbox workers."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from trailrig.agent.plans import validate_result_file
from trailrig.agent.recipes import apply_recipe
from trailrig.agent.server import AgentSidecar
from trailrig.contracts import Task, to_jsonable
from trailrig.errors import ConfigurationError
from trailrig.external.config import ExternalConfig
from trailrig.external.contracts import HarnessRun
from trailrig.external.rewards import ExternalCounterReward
from trailrig.gateway.backends import ScriptedCounterBackend
from trailrig.toolchain import symlink_component_parents

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "external_counter.json"
ADMIN_TOKEN = "agent-secret"
GATEWAY_TOKEN = "gateway-secret"


def _config(**harness_overrides: Any) -> ExternalConfig:
    config = ExternalConfig.load(CONFIG_PATH)
    if harness_overrides:
        config = replace(config, harness=replace(config.harness, **harness_overrides))
    return config


def _sidecar(tmp_path: Path, config: ExternalConfig | None = None) -> AgentSidecar:
    return AgentSidecar(
        config or _config(),
        backend=ScriptedCounterBackend(),
        reward=ExternalCounterReward(),
        results_dir=tmp_path / "agent-runs",
        admin_token=ADMIN_TOKEN,
        gateway_token=GATEWAY_TOKEN,
    )


@pytest.fixture
def sidecar(tmp_path: Path):
    running = _sidecar(tmp_path).start()
    try:
        yield running
    finally:
        running.stop()


def test_symlink_component_parents_cover_intermediate_links(tmp_path: Path) -> None:
    real = tmp_path / "python" / "cpython-3.12.16-triple" / "bin"
    real.mkdir(parents=True)
    interpreter = real / "python3.12"
    interpreter.write_text("")
    alias = tmp_path / "python" / "cpython-3.12-triple"
    try:
        alias.symlink_to("cpython-3.12.16-triple")
        venv_python = tmp_path / "venv" / "bin" / "python"
        venv_python.parent.mkdir(parents=True)
        # Link through the alias component, as uv venvs do, so resolving the
        # venv interpreter passes through the intermediate symlink.
        venv_python.symlink_to(alias / "bin" / "python3.12")
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    parents = symlink_component_parents(venv_python)

    # The venv link itself lives in an already-mounted directory; the uv-style
    # intermediate link must contribute its parent so it exists in the rootfs.
    assert alias.parent in parents


def test_pi_recipe_merges_toolchain_and_env_into_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node_dir = tmp_path / "node" / "bin"
    node_dir.mkdir(parents=True)
    node = node_dir / "node"
    node.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        "trailrig.agent.recipes.locate_pi_cli",
        lambda: (str(node), str(tmp_path / "cli.js")),
    )
    running = _sidecar(tmp_path, _config(recipe="pi")).start()
    try:
        begin, _ = _begin(running, tmp_path)
        plan = begin["plan"]
        assert plan["env"]["PI_OFFLINE"] == "1"
        assert plan["env"]["PI_TELEMETRY"] == "0"
        skill = plan["files"]["/workspace/.agents/skills/trailrig-task/SKILL.md"]
        assert "name: trailrig-task" in skill
        assert not any("trailrig-training-loop" in target for target in plan["files"])
        targets = {mount["target"]: mount for mount in plan["mounts"]}
        assert targets[str(node_dir.resolve())]["read_only"] is True
    finally:
        running.stop()


def test_pi_recipe_rejects_image_mode(tmp_path: Path) -> None:
    running = _sidecar(
        tmp_path,
        _config(recipe="pi", container_image="python:3.12-slim"),
    ).start()
    try:
        workspace = tmp_path / "episode" / "workspace"
        workspace.mkdir(parents=True)
        status, payload = _post(
            running.agent_url + "/v1/sessions",
            {
                "episode_id": "episode-1",
                "experiment_id": "experiment-1",
                "task_id": "external-counter-001",
                "task": to_jsonable(_task()),
                "workspace": str(workspace),
            },
            token=ADMIN_TOKEN,
        )
        assert status == 400
        assert "host-toolchain" in payload["error"]["message"]
        assert running.session_count == 0
    finally:
        running.stop()


def test_unknown_recipe_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown harness recipe"):
        apply_recipe("nope", image_mode=False)


def _fake_cli(tmp_path: Path, name: str) -> Path:
    binary = tmp_path / "tools" / name
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text("", encoding="utf-8")
    return binary


def test_claude_code_recipe_injects_offline_env_and_isolated_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = _fake_cli(tmp_path, "claude")
    monkeypatch.setattr("trailrig.agent.recipes._locate_cli", lambda recipe, name: str(cli))
    running = _sidecar(tmp_path, _config(recipe="claude_code")).start()
    try:
        begin, _ = _begin(running, tmp_path)
        plan = begin["plan"]
        assert plan["env"]["CLAUDE_CONFIG_DIR"] == "/workspace/.trailrig/claude"
        assert plan["env"]["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
        assert plan["env"]["DISABLE_AUTOUPDATER"] == "1"
        settings = json.loads(plan["files"]["/workspace/.trailrig/claude/settings.json"])
        assert settings["permissions"]["defaultMode"] == "acceptEdits"
        assert settings["includeCoAuthoredBy"] is False
        targets = {mount["target"]: mount for mount in plan["mounts"]}
        assert targets[str(cli.parent.resolve())]["read_only"] is True
    finally:
        running.stop()


def test_codex_recipe_writes_a_gateway_provider_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = _fake_cli(tmp_path, "codex")
    monkeypatch.setattr("trailrig.agent.recipes._locate_cli", lambda recipe, name: str(cli))
    running = _sidecar(tmp_path, _config(recipe="codex")).start()
    try:
        begin, _ = _begin(running, tmp_path)
        plan = begin["plan"]
        assert plan["env"]["CODEX_HOME"] == "/workspace/.trailrig/codex"
        assert plan["env"]["HOME"] == "/workspace/.trailrig/codex-home"
        skill = plan["files"][
            "/workspace/.trailrig/codex-home/.agents/skills/trailrig-task/SKILL.md"
        ]
        assert "name: trailrig-task" in skill
        config = plan["files"]["/workspace/.trailrig/codex/config.toml"]
        assert 'model_provider = "trailrig"' in config
        assert f'base_url = "{running.gateway.base_url}"' in config
        assert 'env_key = "TRAILRIG_SESSION_ID"' in config
        assert 'wire_api = "responses"' in config
        assert 'approval_policy = "never"' in config
        targets = {mount["target"]: mount for mount in plan["mounts"]}
        assert targets[str(cli.parent.resolve())]["read_only"] is True
    finally:
        running.stop()


def test_codex_recipe_requires_the_gateway_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = _fake_cli(tmp_path, "codex")
    monkeypatch.setattr("trailrig.agent.recipes._locate_cli", lambda recipe, name: str(cli))
    with pytest.raises(ValueError, match="gateway URL"):
        apply_recipe("codex", image_mode=False)


def test_recipes_require_their_cli_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("trailrig.agent.recipes.shutil.which", lambda name: None)
    with pytest.raises(ValueError, match="'claude' CLI"):
        apply_recipe("claude_code", image_mode=False)
    with pytest.raises(ValueError, match="'codex' CLI"):
        apply_recipe("codex", image_mode=False, gateway_url="http://127.0.0.1:1/v1")


@pytest.mark.parametrize("recipe", ["claude_code", "codex"])
def test_toolchain_recipes_reject_image_mode(recipe: str) -> None:
    with pytest.raises(ValueError, match="host-toolchain"):
        apply_recipe(recipe, image_mode=True)


def _post(
    url: str,
    payload: dict[str, Any],
    *,
    token: str = "",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {token}"} if token else {}),
            **(headers or {}),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def _task() -> Task:
    return Task(
        id="external-counter-001",
        instruction="Start at 1. Add 4. Use the tools, then submit the final total.",
        payload={
            "start": 1,
            "delta": 4,
            "harness_files": {"/workspace/visible_test.py": "print('public test')\n"},
        },
    )


def _begin(
    sidecar: AgentSidecar,
    tmp_path: Path,
    *,
    task_id: str = "external-counter-001",
) -> tuple[dict[str, Any], Path]:
    workspace = tmp_path / "episode" / "workspace"
    workspace.mkdir(parents=True)
    status, payload = _post(
        sidecar.agent_url + "/v1/sessions",
        {
            "episode_id": "episode-1",
            "experiment_id": "experiment-1",
            "task_id": task_id,
            "group_id": task_id,
            "sample_index": 0,
            "task": to_jsonable(_task()),
            "workspace": str(workspace),
        },
        token=ADMIN_TOKEN,
    )
    assert status == 200, payload
    return payload, workspace


def _saved_run(response: dict[str, Any]) -> HarnessRun:
    path = Path(response["run_path"])
    return HarnessRun.from_dict(json.loads(path.read_text(encoding="utf-8")))


def test_begin_plan_and_finish_score_one_run(sidecar: AgentSidecar, tmp_path: Path) -> None:
    begin, workspace = _begin(sidecar, tmp_path)
    session_id = begin["session_id"]
    plan = begin["plan"]

    assert plan["workdir"] == "/workspace"
    assert plan["network"] == "host"
    assert plan["result_file"] == "trailrig_result.json"
    assert plan["timeout_seconds"] == 60
    assert plan["env"]["TRAILRIG_SESSION_ID"] == session_id
    assert plan["env"]["TRAILRIG_RESULT_FILE"] == "/workspace/trailrig_result.json"
    assert plan["env"]["TRAILRIG_MAX_TURNS"] == "4"
    assert plan["env"]["OPENAI_BASE_URL"] == sidecar.gateway_url + "/v1"
    assert plan["env"]["ANTHROPIC_API_KEY"] == session_id
    assert plan["env"]["OPENAI_API_KEY"] == GATEWAY_TOKEN
    assert Path(plan["command"][0]).is_absolute()
    task_payload = json.loads(plan["files"]["/workspace/trailrig_task.json"])
    assert task_payload["id"] == "external-counter-001"
    assert "verification" not in task_payload["payload"]
    assert "harness_files" not in task_payload["payload"]
    assert plan["files"]["/workspace/visible_test.py"] == "print('public test')\n"
    assert not plan.get("image")

    targets = {mount["target"]: mount for mount in plan["mounts"]}
    assert targets[str(PROJECT_ROOT)]["read_only"] is True
    assert plan["mounts"][-1]["target"] == "/tmp"
    assert plan["mounts"][-1]["source"] == str(workspace.parent / "tmp")
    assert plan["mounts"][-1]["read_only"] is False

    status, _ = _post(
        sidecar.gateway_url + "/v1/chat/completions",
        {"model": "test", "messages": [{"role": "user", "content": "Add 4"}]},
        token=GATEWAY_TOKEN,
        headers={"X-TrailRig-Session-ID": session_id},
    )
    assert status == 200

    status, finish = _post(
        sidecar.agent_url + f"/v1/sessions/{session_id}/finish",
        {
            "exit_code": 0,
            "timed_out": False,
            "error": "",
            "stdout": "harness output",
            "stderr": "",
            "result": {"answer": 5, "invalid_tool_calls": 0},
        },
        token=ADMIN_TOKEN,
    )
    assert status == 200, finish
    assert finish["reward"] == pytest.approx(1.0)
    assert finish["success"] is True
    assert finish["eligible"] is True
    assert finish["error"] == ""
    run_path = Path(finish["run_path"])
    assert run_path.is_file()
    assert run_path.name == f"{begin['run_id']}.json"

    run = _saved_run(finish)
    assert run.id == begin["run_id"]
    assert len(run.exchanges) == 1
    assert run.exchanges[0].session_id == session_id
    assert run.total_reward == pytest.approx(1.0)
    assert run.eligible_for_training
    assert (workspace.parent / "stdout.log").read_text(encoding="utf-8") == "harness output"


def test_bridge_network_is_forwarded_and_gateway_urls_are_reachable(
    tmp_path: Path,
) -> None:
    running = _sidecar(tmp_path, _config(network="bridge")).start()
    try:
        begin, _ = _begin(running, tmp_path)
        plan = begin["plan"]
        gateway_port = running.gateway.root_url.rsplit(":", 1)[1]

        assert plan["network"] == "bridge"
        assert plan["env"]["OPENAI_BASE_URL"] == (f"http://10.213.0.1:{gateway_port}/v1")
        assert plan["env"]["ANTHROPIC_BASE_URL"] == (f"http://10.213.0.1:{gateway_port}")
    finally:
        running.stop()


def test_unknown_harness_network_is_rejected(tmp_path: Path) -> None:
    payload = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    payload["task_file"] = str(PROJECT_ROOT / "tasks" / "external_counter.json")
    payload["output_dir"] = str(tmp_path / "runs")
    payload["harness"]["network"] = "overlay"
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ConfigurationError, match="harness.network"):
        ExternalConfig.load(path)


def test_max_turns_limit_is_marked_on_the_run(tmp_path: Path) -> None:
    running = _sidecar(tmp_path, _config(env={"TRAILRIG_MAX_TURNS": "1"})).start()
    try:
        begin, _ = _begin(running, tmp_path)
        session_id = begin["session_id"]
        call = {"model": "test", "messages": [{"role": "user", "content": "Add 4"}]}
        status, _ = _post(
            running.gateway_url + "/v1/chat/completions",
            call,
            token=GATEWAY_TOKEN,
            headers={"X-TrailRig-Session-ID": session_id},
        )
        assert status == 200

        status, payload = _post(
            running.gateway_url + "/v1/chat/completions",
            call,
            token=GATEWAY_TOKEN,
            headers={"X-TrailRig-Session-ID": session_id},
        )
        assert status == 400
        assert "max_turns=1" in payload["error"]["message"]

        status, finish = _post(
            running.agent_url + f"/v1/sessions/{session_id}/finish",
            {
                "exit_code": 0,
                "timed_out": False,
                "stdout": "",
                "stderr": "",
                "result": {"answer": 5, "invalid_tool_calls": 0},
            },
            token=ADMIN_TOKEN,
        )
        assert status == 200, finish
        assert finish["limited"] is True
        assert _saved_run(finish).metadata["limited"] is True
    finally:
        running.stop()


def test_harness_failure_is_recorded_as_infrastructure(
    sidecar: AgentSidecar, tmp_path: Path
) -> None:
    begin, _ = _begin(sidecar, tmp_path)
    status, finish = _post(
        sidecar.agent_url + f"/v1/sessions/{begin['session_id']}/finish",
        {"exit_code": 3, "timed_out": False, "stdout": "", "stderr": "boom"},
        token=ADMIN_TOKEN,
    )
    assert status == 200, finish
    assert finish["reward"] == -1.0
    assert finish["eligible"] is False
    assert finish["success"] is False
    assert finish["error"] == "harness_exit_3"
    run = _saved_run(finish)
    assert run.error == "harness_exit_3"
    assert run.total_reward == -1.0
    assert not run.eligible_for_training


def test_success_without_result_file_is_missing_harness_result(
    sidecar: AgentSidecar, tmp_path: Path
) -> None:
    begin, _ = _begin(sidecar, tmp_path)
    _, finish = _post(
        sidecar.agent_url + f"/v1/sessions/{begin['session_id']}/finish",
        {"exit_code": 0, "timed_out": False, "stdout": "", "stderr": ""},
        token=ADMIN_TOKEN,
    )
    assert finish["error"] == "missing_harness_result"
    assert finish["reward"] == -1.0


def test_abort_records_a_failed_run(sidecar: AgentSidecar, tmp_path: Path) -> None:
    begin, _ = _begin(sidecar, tmp_path)
    status, aborted = _post(
        sidecar.agent_url + f"/v1/sessions/{begin['session_id']}/abort",
        {"error": "sandbox runtime: boom"},
        token=ADMIN_TOKEN,
    )
    assert status == 200, aborted
    assert aborted["reward"] == -1.0
    assert aborted["eligible"] is False
    assert aborted["error"] == "sandbox runtime: boom"
    run = _saved_run(aborted)
    assert run.exit_code is None
    assert run.timed_out is False
    assert run.error == "sandbox runtime: boom"


def test_control_routes_require_the_admin_token(sidecar: AgentSidecar, tmp_path: Path) -> None:
    status, _ = _post(
        sidecar.agent_url + "/v1/sessions",
        {},
        token="wrong",
    )
    assert status == 401
    assert tmp_path.joinpath("agent-runs").is_dir()


def test_sampler_route_requires_the_admin_token_and_a_model_path(
    sidecar: AgentSidecar,
) -> None:
    status, _ = _post(
        sidecar.agent_url + "/v1/admin/sampler",
        {"model_path": "trio://run/sampler_weights/step-1"},
        token="wrong",
    )
    assert status == 401

    status, payload = _post(
        sidecar.agent_url + "/v1/admin/sampler",
        {},
        token=ADMIN_TOKEN,
    )
    assert status == 400
    assert "model_path" in payload["error"]["message"]

    status, _ = _post(
        sidecar.agent_url + "/v1/admin/sampler",
        {"model_path": ""},
        token=ADMIN_TOKEN,
    )
    assert status == 400


def test_admin_sampler_hot_swaps_the_gateway_backend(tmp_path: Path) -> None:
    built: list[str | None] = []

    def factory(config: ExternalConfig) -> ScriptedCounterBackend:
        built.append(config.backend.get("model_path"))
        backend = ScriptedCounterBackend()
        backend.model_version = str(config.backend.get("model_path") or "base-model")
        return backend

    running = AgentSidecar(
        _config(),
        backend=ScriptedCounterBackend(),
        reward=ExternalCounterReward(),
        backend_factory=factory,
        results_dir=tmp_path / "agent-runs",
        admin_token=ADMIN_TOKEN,
        gateway_token=GATEWAY_TOKEN,
    ).start()
    try:
        original = running.gateway.backend
        checkpoint = "trio://run/sampler_weights/step-1"
        status, swapped = _post(
            running.agent_url + "/v1/admin/sampler",
            {"model_path": checkpoint},
            token=ADMIN_TOKEN,
        )
        assert status == 200, swapped
        assert swapped == {"model_path": checkpoint, "model": checkpoint}
        assert running.gateway.backend is not original
        assert running.sampler_model_path == checkpoint
        assert running.config.backend["model_path"] == checkpoint

        # The gateway keeps serving the harness after the swap.
        begin, _ = _begin(running, tmp_path)
        status, _ = _post(
            running.gateway_url + "/v1/chat/completions",
            {"model": "test", "messages": [{"role": "user", "content": "Add 4"}]},
            token=GATEWAY_TOKEN,
            headers={"X-TrailRig-Session-ID": begin["session_id"]},
        )
        assert status == 200

        status, reset = _post(
            running.agent_url + "/v1/admin/sampler",
            {"model_path": None},
            token=ADMIN_TOKEN,
        )
        assert status == 200, reset
        assert reset["model_path"] is None
        assert "model_path" not in running.config.backend
        assert built == [checkpoint, None]
    finally:
        running.stop()


def test_unknown_session_returns_404(sidecar: AgentSidecar) -> None:
    status, _ = _post(
        sidecar.agent_url + "/v1/sessions/missing/finish",
        {},
        token=ADMIN_TOKEN,
    )
    assert status == 404


def test_begin_rejects_a_task_id_mismatch(sidecar: AgentSidecar, tmp_path: Path) -> None:
    workspace = tmp_path / "episode" / "workspace"
    workspace.mkdir(parents=True)
    status, payload = _post(
        sidecar.agent_url + "/v1/sessions",
        {
            "episode_id": "episode-1",
            "experiment_id": "experiment-1",
            "task_id": "different-task",
            "task": to_jsonable(_task()),
            "workspace": str(workspace),
        },
        token=ADMIN_TOKEN,
    )
    assert status == 400
    assert "does not match" in payload["error"]["message"]


def test_image_plan_keeps_the_command_and_mounts_nothing(
    tmp_path: Path,
) -> None:
    config = _config(container_image="python:3.12-slim", command=("python3", "harness.py"))
    running = _sidecar(tmp_path, config).start()
    try:
        begin, _ = _begin(running, tmp_path)
        plan = begin["plan"]
        assert plan["image"] == "python:3.12-slim"
        assert plan["command"] == ["python3", "harness.py"]
        assert plan["mounts"] == []
        assert "PYTHONPATH" not in plan["env"]
        assert "TMPDIR" not in plan["env"]
        assert plan["env"]["TRAILRIG_WORKSPACE"] == "/workspace"
    finally:
        running.stop()


def test_begin_rejects_an_unsafe_result_file(tmp_path: Path) -> None:
    running = _sidecar(tmp_path, _config(result_file="../escape.json")).start()
    try:
        workspace = tmp_path / "episode" / "workspace"
        workspace.mkdir(parents=True)
        status, payload = _post(
            running.agent_url + "/v1/sessions",
            {
                "episode_id": "episode-1",
                "experiment_id": "experiment-1",
                "task_id": "external-counter-001",
                "task": to_jsonable(_task()),
                "workspace": str(workspace),
            },
            token=ADMIN_TOKEN,
        )
        assert status == 400
        assert "result_file" in payload["error"]["message"]
        assert running.session_count == 0
    finally:
        running.stop()


@pytest.mark.parametrize(
    "value",
    ["", "/absolute.json", "../escape.json", "a\\b.json", "."],
)
def test_result_file_validation_rejects_unsafe_paths(value: str) -> None:
    with pytest.raises(ValueError):
        validate_result_file(value)


def test_result_file_validation_normalizes_relative_paths() -> None:
    assert validate_result_file("./result.json") == "result.json"
    assert validate_result_file("nested/result.json") == "nested/result.json"
