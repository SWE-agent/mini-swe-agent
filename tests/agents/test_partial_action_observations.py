import json

import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import (
    DeterministicModel,
    DeterministicResponseAPIToolcallModel,
    DeterministicToolcallModel,
    make_output,
    make_response_api_output,
    make_toolcall_output,
)


@pytest.mark.parametrize(
    ("model_class", "response_kind"),
    [
        (DeterministicModel, "text"),
        (DeterministicToolcallModel, "chat"),
        (DeterministicResponseAPIToolcallModel, "responses"),
    ],
)
def test_completed_actions_survive_later_submission(tmp_path, model_class, response_kind):
    commands = [
        "printf 'diagnostic from first action\\n'",
        "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\npatch content\\n'",
        "touch should-not-exist",
    ]
    actions = [{"command": command, "tool_call_id": f"call_{i}"} for i, command in enumerate(commands)]
    if response_kind == "text":
        response = make_output("Run diagnostics and submit", actions)
    elif response_kind == "chat":
        response = make_toolcall_output(
            None,
            [
                {
                    "id": action["tool_call_id"],
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": action["command"]})},
                }
                for action in actions
            ],
            actions,
        )
    else:
        response = make_response_api_output(None, actions)
    trajectory = tmp_path / "run.traj.json"
    agent = DefaultAgent(
        model_class(outputs=[response]),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="Test agent",
        instance_template="{{ task }}",
        output_path=trajectory,
    )
    assert agent.run("Save diagnostics") == {"exit_status": "Submitted", "submission": "patch content\n"}
    observations = [msg for msg in agent.messages if "raw_output" in msg.get("extra", {})]
    assert len(observations) == 1
    assert observations[0]["extra"]["raw_output"] == "diagnostic from first action\n"
    assert observations[0]["extra"]["returncode"] == 0
    assert not (tmp_path / "should-not-exist").exists()
    assert json.loads(trajectory.read_text())["messages"] == agent.messages
    assert agent.n_calls == 1
