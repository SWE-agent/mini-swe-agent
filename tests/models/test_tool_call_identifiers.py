import json

import pytest

from minisweagent.exceptions import FormatError
from minisweagent.models import get_model
from minisweagent.models.utils.content_string import get_content_string


@pytest.mark.parametrize(("model_class", "responses"), [("openrouter", False), ("openrouter_response", True)])
@pytest.mark.parametrize(
    ("identifier", "valid"), [(None, False), ("", False), (17, False), ([], False), ("call_1", True)]
)
def test_tool_call_requires_usable_identifier(model_class, responses, identifier, valid):
    model = get_model("test-model", config={"model_class": model_class})
    function = {"name": "bash", "arguments": json.dumps({"command": "printf diagnostic"})}
    if responses:
        response = {"output": [{"type": "function_call", "call_id": identifier, **function}]}
    else:
        response = {"choices": [{"message": {"tool_calls": [{"id": identifier, "function": function}]}}]}
    if valid:
        assert model._parse_actions(response) == [{"command": "printf diagnostic", "tool_call_id": identifier}]
        return
    with pytest.raises(FormatError) as exc:
        model._parse_actions(response)
    assert "tool call ID" in get_content_string(exc.value.messages[0])
    assert exc.value.messages[0]["extra"]["interrupt_type"] == "FormatError"


def test_response_legacy_id_stays_supported():
    model = get_model("test-model", config={"model_class": "openrouter_response"})
    response = {
        "output": [{"type": "function_call", "id": "legacy_call", "name": "bash", "arguments": '{"command": "pwd"}'}]
    }
    assert model._parse_actions(response) == [{"command": "pwd", "tool_call_id": "legacy_call"}]
