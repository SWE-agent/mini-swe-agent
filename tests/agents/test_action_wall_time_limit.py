import json

import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.agents.interactive import InteractiveAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicModel, make_output


@pytest.mark.parametrize(("agent_class", "mode"), [(DefaultAgent, None), (InteractiveAgent, "yolo")])
@pytest.mark.parametrize(
    ("delay_in_model", "wall_limit", "expected_status"),
    [(True, 1, "TimeExceeded"), (False, 1, "TimeExceeded"), (False, 0, "Submitted")],
)
def test_no_action_starts_after_wall_time_limit(
    tmp_path, agent_class, mode, delay_in_model, wall_limit, expected_status
):
    actions = [] if delay_in_model else [{"command": "sleep 1.05"}]
    actions += [
        {"command": "touch late-command"},
        {"command": "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\ndone\\n'"},
    ]
    outputs = [make_output("Delayed model", [{"command": "/sleep 1.05"}])] if delay_in_model else []
    outputs.append(make_output("Run commands", actions))
    trajectory = tmp_path / "run.traj.json"
    agent = agent_class(
        DeterministicModel(outputs=outputs),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="Test",
        instance_template="{{ task }}",
        wall_time_limit_seconds=wall_limit,
        output_path=trajectory,
        **({"mode": mode, "confirm_exit": False} if mode else {}),
    )
    assert agent.run("Respect the deadline")["exit_status"] == expected_status
    assert (tmp_path / "late-command").exists() is (expected_status == "Submitted")
    assert json.loads(trajectory.read_text())["info"]["exit_status"] == expected_status
    assert agent.n_calls == 1
