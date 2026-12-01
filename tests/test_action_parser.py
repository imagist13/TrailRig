import pytest

from trailrig.actors.json_action import JsonActionParser
from trailrig.contracts import Completion
from trailrig.errors import ActionParseError


def test_parse_plain_json_action() -> None:
    action = JsonActionParser().parse(Completion('{"tool":"increment","arguments":{"amount":3}}'))

    assert action.name == "increment"
    assert action.arguments == {"amount": 3}


def test_parse_fenced_json_action() -> None:
    action = JsonActionParser().parse(
        Completion('```json\n{"name":"answer","args":{"value":7}}\n```')
    )

    assert action.name == "answer"
    assert action.arguments == {"value": 7}


@pytest.mark.parametrize(
    "text",
    [
        "I will use a tool.",
        '{"tool":"","arguments":{}}',
        '{"tool":"answer","arguments":[]}',
        '{"tool":',
    ],
)
def test_reject_invalid_action_output(text: str) -> None:
    with pytest.raises(ActionParseError):
        JsonActionParser().parse(Completion(text))
