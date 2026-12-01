import json
from pathlib import Path

from trailrig.cli import main


def test_eval_and_replay(tmp_path, capsys) -> None:
    task_file = tmp_path / "tasks.json"
    task_file.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "id": "counter",
                        "instruction": "Start at 2. Add 3. Use the tools, then submit.",
                        "payload": {"start": 2, "delta": 3},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "task_file": str(task_file),
                "output_dir": str(tmp_path / "runs"),
                "run_name": "cli-test",
                "group_size": 2,
                "max_steps": 4,
            }
        ),
        encoding="utf-8",
    )

    assert main(["eval", "--config", str(config_file)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["summary"]["success_rate"] == 1.0

    episode_path = next(Path(output["run_dir"], "episodes").glob("*.json"))
    assert main(["replay", str(episode_path)]) == 0
    replay = json.loads(capsys.readouterr().out)
    assert replay["task_id"] == "counter"
    assert replay["success"] is True
    assert [turn["action"] for turn in replay["turns"]] == ["increment", "answer"]
