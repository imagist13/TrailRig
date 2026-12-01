import json
from types import SimpleNamespace

from trailrig.contracts import Completion
from trailrig.external.contracts import HarnessRun
from trailrig.external.rewards import PiArtifactReward
from trailrig.integrations.pi import write_pi_models


def test_write_pi_models_points_to_trailrig_gateway(tmp_path) -> None:
    path = write_pi_models(
        tmp_path / "agent",
        gateway_url="http://127.0.0.1:1234/v1",
        model="Qwen/Qwen3.5-4B",
        temperature=1.0,
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    provider = payload["providers"]["trailrig"]
    assert provider["baseUrl"] == "http://127.0.0.1:1234/v1"
    assert provider["api"] == "openai-completions"
    assert provider["apiKey"] == "$OPENAI_API_KEY"
    assert provider["authHeader"] is True
    assert provider["models"][0]["id"] == "Qwen/Qwen3.5-4B"
    assert provider["models"][0]["samplingParams"] == {"temperature": 1.0}


def test_pi_artifact_reward_checks_workspace(tmp_path) -> None:
    run = HarnessRun.create(
        task=SimpleNamespace(id="pi-task"),
        group_id="pi-task",
        sample_index=0,
        harness_name="pi",
        model_version="fake",
        workspace=str(tmp_path),
        stdout_path=str(tmp_path / "stdout.log"),
        stderr_path=str(tmp_path / "stderr.log"),
    )
    run.exit_code = 0
    run.exchanges = (
        SimpleNamespace(
            response=SimpleNamespace(
                completion=Completion(
                    text="done",
                    prompt_token_ids=(1,),
                    response_token_ids=(2,),
                    response_logprobs=(-0.1,),
                )
            )
        ),
    )
    task = SimpleNamespace(
        payload={"expected_files": {"answer.txt": "42"}},
    )
    (tmp_path / "answer.txt").write_text("42\n", encoding="utf-8")

    reward = PiArtifactReward().score(task, run)

    assert reward.success
    assert reward.total == 1.0
    assert reward.metadata["missing_files"] == []
    assert reward.metadata["mismatched_files"] == {}
