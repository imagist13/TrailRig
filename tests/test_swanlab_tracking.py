from pathlib import Path

from trailrig.storage import RunStore
from trailrig.tracking.factory import build_metrics_sink, prefixed
from trailrig.tracking.jsonl_sink import JsonlMetricsSink
from trailrig.tracking.swanlab_sink import SwanLabMetricsSink


class _FakeSwanLab:
    def __init__(self) -> None:
        self.init_kwargs = None
        self.logs = []
        self.finished = None

    def init(self, **kwargs):
        self.init_kwargs = kwargs

    def log(self, data, step=None):
        self.logs.append((dict(data), step))

    def finish(self, state="success", error=None):
        self.finished = (state, error)


def test_swanlab_sink_forwards_metrics_and_config() -> None:
    sdk = _FakeSwanLab()
    sink = SwanLabMetricsSink(
        project="TrailRig",
        name="run-1",
        mode="offline",
        tags=["pi", "humaneval"],
        config={"model": "Qwen/Qwen3.5-4B"},
        sdk=sdk,
    )

    sink.log({"eval/success_rate": 0.8}, step=2)
    sink.finish()

    assert sdk.init_kwargs["project"] == "TrailRig"
    assert sdk.init_kwargs["mode"] == "offline"
    assert sdk.init_kwargs["tags"] == ["pi", "humaneval"]
    assert sdk.init_kwargs["config"] == {"model": "Qwen/Qwen3.5-4B"}
    assert sdk.logs == [({"eval/success_rate": 0.8}, 2)]
    assert sdk.finished == ("success", None)


def test_swanlab_sink_omits_unplottable_string_metrics() -> None:
    sdk = _FakeSwanLab()
    sink = SwanLabMetricsSink(
        project="TrailRig",
        name="run-1",
        config={},
        sdk=sdk,
    )

    sink.log(
        {
            "train/loss": 0.5,
            "train/optimizer": "pytrio",
            "run/state": "success",
        },
        step=1,
    )

    assert sdk.logs == [({"train/loss": 0.5}, 1)]


def test_jsonl_metrics_sink_keeps_local_source_of_truth(tmp_path) -> None:
    store = RunStore(tmp_path / "run")
    sink = JsonlMetricsSink(store)

    sink.log({"train/loss": 0.5}, step=3)
    sink.finish()

    metrics = (store.run_dir / "metrics.jsonl").read_text(encoding="utf-8")
    assert '"step": 3' in metrics
    assert '"train/loss": 0.5' in metrics
    assert '"run/state": "success"' in metrics


def test_disabled_tracking_still_creates_jsonl_sink(tmp_path) -> None:
    store = RunStore(tmp_path / "run")
    sink = build_metrics_sink(store, tracking=None, run_config={})

    sink.log({"rollout/reward": 1.0}, step=0)
    sink.finish()

    assert (Path(store.run_dir) / "metrics.jsonl").exists()


def test_metric_prefix_flattens_nested_mappings() -> None:
    metrics = prefixed(
        "rollout",
        {"success_rate": 0.5, "errors": {"timeout": 2}},
    )

    assert metrics == {
        "rollout/success_rate": 0.5,
        "rollout/errors/timeout": 2,
    }
