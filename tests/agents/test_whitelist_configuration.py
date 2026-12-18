import json
import re

import pytest

from minisweagent.agents.interactive import InteractiveAgent, InteractiveAgentConfig
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models import GLOBAL_MODEL_STATS
from minisweagent.models.test_models import DeterministicModel, make_output


@pytest.mark.parametrize(
    ("patterns", "error"),
    [
        (["["], "unterminated character set"),
        (["("], "unterminated subpattern"),
        ([r"^echo ", r"\q"], "bad escape"),
    ],
)
def test_invalid_whitelist_fails_before_billed_query(patterns, error, tmp_path, reset_global_stats):
    model = DeterministicModel(
        outputs=[make_output("Run command", [{"command": "printf ran > observed.txt"}], cost=0.25)],
        cost_per_call=0.25,
    )
    trajectory = tmp_path / "run.traj.json"

    with pytest.raises(re.error, match=error):
        InteractiveAgent(
            model,
            LocalEnvironment(cwd=str(tmp_path)),
            system_template="system",
            instance_template="{{task}}",
            whitelist_actions=patterns,
            output_path=trajectory,
        ).run("Run a command")

    assert GLOBAL_MODEL_STATS.n_calls == 0
    assert GLOBAL_MODEL_STATS.cost == 0
    assert model.current_index == -1
    assert not trajectory.exists()
    assert not (tmp_path / "observed.txt").exists()


def test_configuration_validates_every_whitelist_pattern():
    with pytest.raises(re.error, match="unterminated character set"):
        InteractiveAgentConfig(
            system_template="system",
            instance_template="{{task}}",
            whitelist_actions=[".*", "["],
        )


@pytest.mark.parametrize(
    ("patterns", "confirms_unmatched"),
    [([r"^printf\b"], True), ((r"^never$", r"(?i)^PRINTF\b"), True), ([""], False)],
)
def test_valid_whitelist_keeps_matching_and_serialization(patterns, confirms_unmatched, tmp_path, reset_global_stats):
    model = DeterministicModel(
        outputs=[
            make_output(
                "Finish",
                [{"command": "printf ran > observed.txt; printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\ndone\\n'"}],
                cost=0.25,
            )
        ],
        cost_per_call=0.25,
    )
    trajectory = tmp_path / "run.traj.json"
    agent = InteractiveAgent(
        model,
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="system",
        instance_template="{{task}}",
        whitelist_actions=patterns,
        confirm_exit=False,
        output_path=trajectory,
    )

    assert agent._should_ask_confirmation("pwd") is confirms_unmatched
    assert agent.run("Finish")["exit_status"] == "Submitted"
    assert (tmp_path / "observed.txt").read_text() == "ran"
    saved = json.loads(trajectory.read_text())
    assert saved["info"]["config"]["agent"]["whitelist_actions"] == list(patterns)
    assert saved["info"]["submission"] == "done\n"
    assert agent.cost == GLOBAL_MODEL_STATS.cost == 0.25
    assert agent.n_calls == GLOBAL_MODEL_STATS.n_calls == 1
