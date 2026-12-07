import json

from minisweagent.agents.interactive import InteractiveAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicResponseAPIToolcallModel, make_response_api_output
from minisweagent.run.utilities.inspector import TrajectoryInspector


def test_response_turn_prints_agent_step_and_cost(tmp_path, capsys):
    agent = InteractiveAgent(
        DeterministicResponseAPIToolcallModel(
            outputs=[
                make_response_api_output(
                    "Inspect checkout", [{"command": "printf diagnostic", "tool_call_id": "call_1"}]
                )
            ]
        ),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="Test",
        instance_template="{{ task }}",
        mode="yolo",
        confirm_exit=False,
    )
    agent.add_messages(agent.model.format_message(role="user", content="Begin"))
    agent.step()
    output = capsys.readouterr().out
    assert "mini-swe-agent (step 1, $1.00):" in output
    assert "Inspect checkout" in output
    assert "Unknown:" not in output
    assert agent.messages[-1]["type"] == "function_call_output"


async def test_inspector_labels_response_turn_as_assistant(tmp_path):
    response = make_response_api_output("Inspect checkout", [{"command": "pwd", "tool_call_id": "call_1"}])
    trajectory = tmp_path / "response.traj.json"
    trajectory.write_text(json.dumps({"messages": [{"role": "user", "content": "Begin"}, response]}))
    app = TrajectoryInspector([trajectory])
    async with app.run_test() as pilot:
        await pilot.press("l")
        await pilot.pause()
        headers = [str(widget.render()) for widget in app.query(".message-header")]
        assert any("ASSISTANT" in header for header in headers)
        assert not any("UNKNOWN" in header for header in headers)
