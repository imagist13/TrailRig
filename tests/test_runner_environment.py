import sys

from trailrig.contracts import Task
from trailrig.external.contracts import HarnessSpec
from trailrig.external.runner import LocalHarnessRunner
from trailrig.gateway.backends import ScriptedCounterBackend
from trailrig.gateway.server import ModelGateway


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
