import os
from pathlib import Path

import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicModel, make_output


@pytest.mark.parametrize(("key", "value"), [("PATH", "/task/bin"), ("MSWEA_TASK_TEMPLATE_VALUE", "task-specific")])
def test_agent_prompt_matches_the_executed_environment(tmp_path: Path, key: str, value: str):
    original = os.environ.get(key)
    env = LocalEnvironment(cwd=str(tmp_path), env={key: value})
    agent = DefaultAgent(
        DeterministicModel(
            outputs=[
                make_output("Read environment", [{"command": f'printf "%s" "${key}"'}], cost=0),
                make_output("Finish", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}], cost=0),
            ],
            cost_per_call=0,
        ),
        env,
        system_template="{{ " + key + " }}",
        instance_template="{{ task }}",
    )

    assert agent.run("Check the configured environment")["exit_status"] == "Submitted"
    assert agent.messages[0]["content"] == value
    assert agent.messages[3]["extra"]["raw_output"] == value
    assert env.get_template_vars(**{key: "explicit-template-override"})[key] == "explicit-template-override"
    assert os.environ.get(key) == original
