import json

from trailrig.contracts import Action, Task
from trailrig.harness.counter import CounterHarness


def test_counter_harness_increment_and_answer() -> None:
    task = Task("counter", "Start at 1. Add 4.", {"start": 1, "delta": 4})
    harness = CounterHarness()

    reset = harness.reset(task)
    assert reset.data["total"] == 1

    increment = harness.step(Action("increment", {"amount": 4}))
    assert increment.tool_result.ok
    assert increment.observation.data["total"] == 5
    assert not increment.done

    answer = harness.step(Action("answer", {"value": 5}))
    assert answer.tool_result.ok
    assert answer.done


def test_counter_harness_rejects_invalid_arguments() -> None:
    task = Task("counter", "Start at 2. Add 1.", {"start": 2, "delta": 1})
    harness = CounterHarness()
    harness.reset(task)

    result = harness.step(Action("increment", {"amount": "one"}))

    assert not result.tool_result.ok
    assert result.tool_result.error == "invalid_argument"


def test_counter_harness_can_hide_current_total() -> None:
    task = Task(
        "hidden",
        "Start at 481516234. Add 729384651.",
        {"start": 481516234, "delta": 729384651, "reveal_total": False},
    )
    harness = CounterHarness()

    reset = harness.reset(task)
    result = harness.step(Action("increment", {"amount": 729384651}))

    assert "total" not in json.loads(reset.content)
    assert result.observation.content == '{"status": "incremented"}'
