import sys

from trailrig.contracts import Completion, Task, stable_text_tokens
from trailrig.external.contracts import HarnessSpec
from trailrig.external.runner import LocalHarnessRunner
from trailrig.gateway.backends import ScriptedCounterBackend
from trailrig.gateway.contracts import ChatCompletionRequest, GatewayCompletion
from trailrig.gateway.server import ModelGateway


class _TextBackend:
    model_version = "anthropic-probe-v1"

    def complete(
        self,
        request: ChatCompletionRequest,
        *,
        session_id: str = "default",
    ) -> GatewayCompletion:
        del request, session_id
        response_tokens = stable_text_tokens("pong")
        return GatewayCompletion(
            completion=Completion(
                text="pong",
                prompt_token_ids=stable_text_tokens("prompt"),
                response_token_ids=response_tokens,
                response_logprobs=tuple(-0.01 for _ in response_tokens),
                finish_reason="stop",
                usage={},
            )
        )


def test_external_runner_does_not_inherit_secret_environment(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PYTRIO_API_KEY", "must-not-leak")
    monkeypatch.setenv("HF_TOKEN", "must-not-leak")
    script = tmp_path / "probe.py"
    script.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "Path(os.environ['TRAILRIG_RESULT_FILE']).write_text(json.dumps({\n"
        "  'pytrio': os.environ.get('PYTRIO_API_KEY'),\n"
        "  'hf': os.environ.get('HF_TOKEN'),\n"
        "  'gateway': os.environ.get('OPENAI_BASE_URL'),\n"
        "  'anthropic_gateway': os.environ.get('ANTHROPIC_BASE_URL'),\n"
        "  'anthropic_key': os.environ.get('ANTHROPIC_API_KEY'),\n"
        "  'session': os.environ.get('TRAILRIG_SESSION_ID'),\n"
        "}))\n",
        encoding="utf-8",
    )
    task = Task("probe", "Inspect environment.", {"start": 0, "delta": 0})

    with ModelGateway(ScriptedCounterBackend()) as gateway:
        runner = LocalHarnessRunner(
            gateway=gateway,
            spec=HarnessSpec(
                name="environment-probe",
                command=(sys.executable, str(script)),
                timeout_seconds=10,
            ),
            output_dir=tmp_path / "runs",
            model="scripted",
        )
        run = runner.run(task, group_id=task.id, sample_index=0)

    assert run.process_completed
    assert run.result["pytrio"] is None
    assert run.result["hf"] is None
    assert str(run.result["gateway"]).startswith("http://127.0.0.1:")
    assert str(run.result["gateway"]).endswith("/v1")
    assert str(run.result["anthropic_gateway"]).startswith("http://127.0.0.1:")
    assert not str(run.result["anthropic_gateway"]).endswith("/v1")
    assert run.result["anthropic_key"] == run.result["session"]


def test_runner_drives_an_anthropic_harness_into_its_session(tmp_path) -> None:
    script = tmp_path / "anthropic_probe.py"
    script.write_text(
        "import json, os, urllib.request\n"
        "from pathlib import Path\n"
        "payload = json.dumps({'model': 'probe', 'max_tokens': 16,\n"
        "  'messages': [{'role': 'user', 'content': 'ping'}]}).encode()\n"
        "request = urllib.request.Request(\n"
        "    os.environ['ANTHROPIC_BASE_URL'] + '/v1/messages', data=payload,\n"
        "    headers={'x-api-key': os.environ['ANTHROPIC_API_KEY'],\n"
        "             'content-type': 'application/json'}, method='POST')\n"
        "with urllib.request.urlopen(request, timeout=10) as response:\n"
        "    body = json.loads(response.read())\n"
        "Path(os.environ['TRAILRIG_RESULT_FILE']).write_text(json.dumps({\n"
        "    'text': body['content'][0]['text'], 'protocol': body['type']}))\n",
        encoding="utf-8",
    )
    task = Task("anthropic-probe", "Say pong.", {})

    with ModelGateway(_TextBackend()) as gateway:
        runner = LocalHarnessRunner(
            gateway=gateway,
            spec=HarnessSpec(
                name="anthropic-probe",
                command=(sys.executable, str(script)),
                timeout_seconds=10,
            ),
            output_dir=tmp_path / "runs",
            model="probe",
        )
        run = runner.run(task, group_id=task.id, sample_index=0)

    assert run.process_completed
    assert run.result == {"text": "pong", "protocol": "message"}
    assert len(run.exchanges) == 1
    assert run.exchanges[0].task_id == task.id
    assert run.exchanges[0].request.messages == ({"role": "user", "content": "ping"},)
