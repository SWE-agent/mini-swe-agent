import pytest
from pydantic import ValidationError

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicModel, make_output


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cost_limit", -1),
        ("cost_limit", float("nan")),
        ("cost_limit", float("inf")),
        ("cost_limit", float("-inf")),
        ("step_limit", -1),
        ("wall_time_limit_seconds", -1),
        ("max_consecutive_format_errors", -1),
    ],
)
def test_invalid_limits_rejected_before_agent_queries(tmp_path, field, value):
    model = DeterministicModel(outputs=[])
    with pytest.raises(ValidationError, match=field):
        DefaultAgent(
            model,
            LocalEnvironment(cwd=str(tmp_path)),
            system_template="Test agent",
            instance_template="{{ task }}",
            **{field: value},
        )
    assert model.current_index == -1
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(("cost_limit", "expected_status"), [(0, "Submitted"), (0.5, "LimitsExceeded")])
def test_zero_and_positive_limits_keep_documented_behavior(tmp_path, cost_limit, expected_status):
    model = DeterministicModel(
        outputs=[
            make_output("First command", [{"command": "printf diagnostic"}]),
            make_output("Submit", [{"command": "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\ndone\\n'"}]),
        ]
    )
    agent = DefaultAgent(
        model,
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="Test agent",
        instance_template="{{ task }}",
        cost_limit=cost_limit,
        step_limit=0,
        wall_time_limit_seconds=0,
        max_consecutive_format_errors=0,
    )
    assert agent.run("Check limits")["exit_status"] == expected_status
    assert agent.n_calls == (2 if cost_limit == 0 else 1)
    assert agent.cost == agent.n_calls
