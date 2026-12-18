import json

import pytest
from openai.types.chat import ChatCompletionMessageCustomToolCall

from minisweagent.exceptions import FormatError
from minisweagent.models.openrouter_model import OpenRouterModel
from minisweagent.models.requesty_model import RequestyModel
from minisweagent.models.utils.actions_toolcall import parse_toolcall_actions


def test_sdk_custom_tool_call_uses_recoverable_format_error():
    call = ChatCompletionMessageCustomToolCall(
        id="call_custom", type="custom", custom={"name": "bash", "input": "echo custom"}
    )
    with pytest.raises(FormatError) as exc:
        parse_toolcall_actions([call], format_error_template="{{ error }}")
    assert exc.value.messages[0]["extra"]["interrupt_type"] == "FormatError"
    assert "Unknown tool" in exc.value.messages[0]["content"]


@pytest.mark.parametrize(("model_class",), [(OpenRouterModel,), (RequestyModel,)])  # noqa: PT006
@pytest.mark.parametrize(
    ("malformed",),  # noqa: PT006
    [
        ({"type": "custom", "custom": {"name": "bash", "input": "echo custom"}},),
        ({"type": "function", "function": None},),
        ({"type": "function", "function": "invalid"},),
    ],
)
def test_missing_function_does_not_crash_the_parser(model_class, malformed: dict):
    model = model_class(model_name="test-model")
    valid = {
        "id": "call_valid",
        "type": "function",
        "function": {"name": "bash", "arguments": json.dumps({"command": "echo ready"})},
    }
    with pytest.raises(FormatError) as exc:
        model._parse_actions({"choices": [{"message": {"tool_calls": [valid, {"id": "call_bad", **malformed}]}}]})
    assert exc.value.messages[0]["extra"]["interrupt_type"] == "FormatError"
    assert model._parse_actions({"choices": [{"message": {"tool_calls": [valid]}}]}) == [
        {"command": "echo ready", "tool_call_id": "call_valid"}
    ]
