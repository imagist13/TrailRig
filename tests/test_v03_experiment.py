import json

from trailrig.external.config import ExternalConfig
from trailrig.external.runner import build_docker_command
from trailrig.provenance import collect_provenance, file_sha256


def test_external_config_supports_split_and_container(tmp_path) -> None:
    task_file = tmp_path / "tasks.json"
    task_file.write_text(
        json.dumps(
            [
                {
                    "id": "dev-task",
                    "instruction": "Write a file.",
                    "metadata": {"split": "dev"},
                }
            ]
        ),
        encoding="utf-8",
    )
    config_file = tmp_path / "configs" / "experiment.json"
    config_file.parent.mkdir()
    config_file.write_text(
        json.dumps(
            {
                "task_file": "../tasks.json",
                "output_dir": "../runs",
                "group_size": 2,
                "task_split": "dev",
                "max_tasks": 1,
                "harness": {
                    "name": "pi-container",
                    "command": ["python", "/opt/trailrig/examples/pi_harness.py"],
                    "container_image": "trailrig-pi:1.5.2",
                },
            }
        ),
        encoding="utf-8",
    )

    config = ExternalConfig.load(config_file)

    assert config.task_split == "dev"
    assert config.max_tasks == 1
    assert config.harness.container_image == "trailrig-pi:1.5.2"


def test_docker_command_mounts_only_one_workspace(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "trailrig.external.runner.shutil.which",
        lambda name: "docker" if name == "docker" else None,
    )

    command = build_docker_command(
        workspace=tmp_path,
        env={"OPENAI_API_KEY": "local", "TRAILRIG_TASK_ID": "task"},
        image="trailrig-pi:1.5.2",
        command=("python", "/opt/trailrig/examples/pi_harness.py"),
    )

    assert "--rm" in command
    assert f"type=bind,source={tmp_path},target=/workspace" in command
    assert "--memory" in command
    assert "--pids-limit" in command
    assert command[-3:] == (
        "trailrig-pi:1.5.2",
        "python",
        "/opt/trailrig/examples/pi_harness.py",
    )


def test_provenance_hashes_task_file(tmp_path) -> None:
    task_file = tmp_path / "tasks.json"
    task_file.write_text("[]", encoding="utf-8")

    provenance = collect_provenance(
        project_root=tmp_path,
        task_file=task_file,
        extra={"split": "dev"},
    )

    assert provenance["task_sha256"] == file_sha256(task_file)
    assert provenance["extra"] == {"split": "dev"}
    assert provenance["trailrig_version"]
