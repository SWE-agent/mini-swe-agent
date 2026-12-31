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
    ("model_class", "kind"),
    [
        (DeterministicModel, "text"),
        (DeterministicToolcallModel, "chat"),
        (DeterministicResponseAPIToolcallModel, "responses"),
    ],
)
def test_output_task_variable_does_not_replace_action_observation(tmp_path, model_class, kind):
    actions = [{"command": "printf diagnostic", "tool_call_id": "call_1"}]
    if kind == "text":
        response = make_output("Run", actions)
    elif kind == "chat":
        response = make_toolcall_output(None, [], actions)
    else:
        response = make_response_api_output(None, actions)
    agent = DefaultAgent(
        model_class(outputs=[response], observation_template="{{ output.output }} / {{ report }}"),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="Test",
        instance_template="Write to {{ output }}",
        step_limit=1,
    )
    assert agent.run("Observe", output="artifact.txt", report="report tag")["exit_status"] == "LimitsExceeded"
    observation = next(message for message in agent.messages if "raw_output" in message.get("extra", {}))
    assert observation.get("content", observation.get("output")) == "diagnostic / report tag"
    assert observation["extra"]["raw_output"] == "diagnostic"
    assert agent.extra_template_vars["output"] == "artifact.txt"
    assert agent.n_calls == 1
