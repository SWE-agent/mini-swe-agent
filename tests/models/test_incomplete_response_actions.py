import json
from pathlib import Path

import pytest
from openai.types.responses import ResponseFunctionToolCall

from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import FormatError
from minisweagent.models.utils.actions_toolcall_response import parse_toolcall_actions_response


def _execute_response_calls(output: list, cwd: Path) -> list[dict]:
    return [
        LocalEnvironment(cwd=str(cwd)).execute(action)
        for action in parse_toolcall_actions_response(output, format_error_template="{{ error }}")
    ]


@pytest.mark.parametrize(
    ("status", "as_object"),
    [("incomplete", False), ("in_progress", False), ("incomplete", True), ("in_progress", True)],
)
def test_unfinished_response_calls_do_not_reach_execution(tmp_path: Path, status: str, as_object: bool):
    calls = [
        {
            "type": "function_call",
            "name": "bash",
            "call_id": "complete",
            "status": "completed",
            "arguments": json.dumps({"command": "echo complete > complete.txt"}),
        },
        {
            "type": "function_call",
            "name": "bash",
            "call_id": "unfinished",
            "status": status,
            "arguments": json.dumps({"command": "echo unfinished > unfinished.txt"}),
        },
    ]
    output = [ResponseFunctionToolCall(**call) for call in calls] if as_object else calls
    with pytest.raises(FormatError) as exc:
        _execute_response_calls(output, tmp_path)

    assert status in exc.value.messages[0]["content"][0]["text"]
    assert not list(tmp_path.glob("*.txt"))


@pytest.mark.parametrize(("status",), [("completed",), (None,)])  # noqa: PT006
def test_completed_and_legacy_calls_still_execute(tmp_path: Path, status: str | None):
    call = {
        "type": "function_call",
        "name": "bash",
        "call_id": "ready",
        "arguments": json.dumps({"command": "echo ready > ready.txt"}),
    }
    if status is not None:
        call["status"] = status
    actions = parse_toolcall_actions_response([call], format_error_template="{{ error }}")

    assert LocalEnvironment(cwd=str(tmp_path)).execute(actions[0])["returncode"] == 0
    assert (tmp_path / "ready.txt").read_text().strip() == "ready"
