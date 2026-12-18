from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from minisweagent.exceptions import FormatError
from minisweagent.models.utils.actions_toolcall import (
    BASH_TOOL,
    format_toolcall_observation_messages,
    parse_toolcall_actions,
)
from minisweagent.models.utils.actions_toolcall_response import parse_toolcall_actions_response


class TestParseToolcallActions:
    def test_empty_tool_calls_raises_format_error(self):
        with pytest.raises(FormatError) as exc_info:
            parse_toolcall_actions([], format_error_template="{{ error }}")
        assert "No tool calls found" in exc_info.value.messages[0]["content"]

    def test_none_tool_calls_raises_format_error(self):
        with pytest.raises(FormatError) as exc_info:
            parse_toolcall_actions(None, format_error_template="{{ error }}")
        assert "No tool calls found" in exc_info.value.messages[0]["content"]

    def test_template_kwargs_exposed_to_format_error_template(self):
        template = "{% if finish_reason == 'length' %}cut off{% else %}{{ error }}{% endif %}"
        # no-tool-call path
        with pytest.raises(FormatError) as exc:
            parse_toolcall_actions([], format_error_template=template, template_kwargs={"finish_reason": "length"})
        assert exc.value.messages[0]["content"] == "cut off"
        # bad-arguments path
        bad = MagicMock()
        bad.function.name = "bash"
        bad.function.arguments = "{not json"
        bad.id = "call_1"
        with pytest.raises(FormatError) as exc:
            parse_toolcall_actions([bad], format_error_template=template, template_kwargs={"finish_reason": "length"})
        assert exc.value.messages[0]["content"] == "cut off"

    def test_valid_bash_tool_call(self):
        tool_call = MagicMock()
        tool_call.function.name = "bash"
        tool_call.function.arguments = '{"command": "echo hello"}'
        tool_call.id = "call_123"
        assert parse_toolcall_actions([tool_call], format_error_template="{{ error }}") == [
            {"command": "echo hello", "tool_call_id": "call_123"}
        ]

    def test_multiple_valid_tool_calls(self):
        calls = []
        for i in range(3):
            tc = MagicMock()
            tc.function.name = "bash"
            tc.function.arguments = f'{{"command": "cmd{i}"}}'
            tc.id = f"call_{i}"
            calls.append(tc)
        result = parse_toolcall_actions(calls, format_error_template="{{ error }}")
        assert len(result) == 3
        assert result[0] == {"command": "cmd0", "tool_call_id": "call_0"}
        assert result[2] == {"command": "cmd2", "tool_call_id": "call_2"}

    def test_unknown_tool_raises_format_error(self):
        tool_call = MagicMock()
        tool_call.function.name = "unknown_tool"
        tool_call.function.arguments = '{"command": "test"}'
        tool_call.id = "call_1"
        with pytest.raises(FormatError) as exc_info:
            parse_toolcall_actions([tool_call], format_error_template="{{ error }}")
        assert exc_info.value.messages[0]["content"] == "Unknown tool 'unknown_tool'."

    def test_invalid_json_raises_format_error(self):
        tool_call = MagicMock()
        tool_call.function.name = "bash"
        tool_call.function.arguments = "not valid json"
        tool_call.id = "call_1"
        with pytest.raises(FormatError) as exc_info:
            parse_toolcall_actions([tool_call], format_error_template="{{ error }}")
        assert (
            exc_info.value.messages[0]["content"]
            == "Error parsing tool call arguments: Expecting value: line 1 column 1 (char 0)."
        )

    def test_missing_command_raises_format_error(self):
        tool_call = MagicMock()
        tool_call.function.name = "bash"
        tool_call.function.arguments = '{"other_arg": "value"}'
        tool_call.id = "call_1"
        with pytest.raises(FormatError) as exc_info:
            parse_toolcall_actions([tool_call], format_error_template="{{ error }}")
        assert exc_info.value.messages[0]["content"] == "Missing 'command' argument in bash tool call."


@pytest.mark.parametrize(
    ("parser", "name", "arguments", "expected_error"),
    [
        (
            "chat",
            "bash",
            "not valid json",
            "Error parsing tool call arguments: Expecting value: line 1 column 1 (char 0).",
        ),
        (
            "response",
            "bash",
            "not valid json",
            "Error parsing tool call arguments: Expecting value: line 1 column 1 (char 0).",
        ),
        ("chat", "lookup", '{"query": "example"}', "Unknown tool 'lookup'."),
        ("response", "lookup", '{"query": "example"}', "Unknown tool 'lookup'."),
        (
            "chat",
            "lookup",
            "not valid json",
            "Error parsing tool call arguments: Expecting value: line 1 column 1 (char 0). Unknown tool 'lookup'.",
        ),
        (
            "response",
            "lookup",
            "not valid json",
            "Error parsing tool call arguments: Expecting value: line 1 column 1 (char 0). Unknown tool 'lookup'.",
        ),
        ("chat", "bash", '["not", "an", "object"]', "Missing 'command' argument in bash tool call."),
        ("response", "bash", '["not", "an", "object"]', "Missing 'command' argument in bash tool call."),
    ],
)
def test_validation_error_does_not_include_inapplicable_missing_command_error(parser, name, arguments, expected_error):
    if parser == "chat":
        tool_call = SimpleNamespace(id="call_1", function=SimpleNamespace(name=name, arguments=arguments))
        with pytest.raises(FormatError) as exc_info:
            parse_toolcall_actions([tool_call], format_error_template="{{ error }}")
        assert exc_info.value.messages[0]["content"] == expected_error
    else:
        with pytest.raises(FormatError) as exc_info:
            parse_toolcall_actions_response(
                [{"type": "function_call", "call_id": "call_1", "name": name, "arguments": arguments}],
                format_error_template="{{ error }}",
            )
        assert exc_info.value.messages[0]["content"] == [{"type": "input_text", "text": expected_error}]


class TestFormatToolcallObservationMessages:
    def test_basic_formatting(self):
        actions = [{"command": "echo test", "tool_call_id": "call_1"}]
        outputs = [{"output": "test output", "returncode": 0}]
        result = format_toolcall_observation_messages(
            actions=actions, outputs=outputs, observation_template="{{ output.output }}"
        )
        assert len(result) == 1
        assert result[0]["role"] == "tool"
        assert result[0]["tool_call_id"] == "call_1"
        assert result[0]["content"] == "test output"
        assert result[0]["extra"]["returncode"] == 0

    def test_multiple_outputs(self):
        actions = [
            {"command": "cmd1", "tool_call_id": "call_1"},
            {"command": "cmd2", "tool_call_id": "call_2"},
        ]
        outputs = [{"output": "out1", "returncode": 0}, {"output": "out2", "returncode": 1}]
        result = format_toolcall_observation_messages(
            actions=actions, outputs=outputs, observation_template="{{ output.output }}"
        )
        assert len(result) == 2
        assert result[0]["tool_call_id"] == "call_1"
        assert result[0]["content"] == "out1"
        assert result[1]["tool_call_id"] == "call_2"
        assert result[1]["content"] == "out2"

    def test_with_template_vars(self):
        actions = [{"command": "test", "tool_call_id": "call_1"}]
        outputs = [{"output": "result", "returncode": 0}]
        result = format_toolcall_observation_messages(
            actions=actions,
            outputs=outputs,
            observation_template="{{ output.output }} - {{ custom_var }}",
            template_vars={"custom_var": "extra_info"},
        )
        assert result[0]["content"] == "result - extra_info"

    def test_exception_info_in_extra(self):
        actions = [{"command": "test", "tool_call_id": "call_1"}]
        outputs = [{"output": "", "returncode": 1, "exception_info": "Error occurred", "extra": {"detail": "more"}}]
        result = format_toolcall_observation_messages(
            actions=actions, outputs=outputs, observation_template="{{ output.output }}"
        )
        assert result[0]["extra"]["exception_info"] == "Error occurred"
        assert result[0]["extra"]["detail"] == "more"


class TestBashTool:
    def test_bash_tool_structure(self):
        assert BASH_TOOL["type"] == "function"
        assert BASH_TOOL["function"]["name"] == "bash"
        assert "command" in BASH_TOOL["function"]["parameters"]["properties"]
        assert "command" in BASH_TOOL["function"]["parameters"]["required"]
