import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from tests.context.conftest import SUBMIT, make_model


def test_compact(agent_config):
    model = make_model([("echo a", 100), ("echo b", 950), ("echo c", 950), (SUBMIT, 300)])
    agent = DefaultAgent(model, LocalEnvironment(), **agent_config)  # compaction is the default
    assert agent.run("task")["exit_status"] == "Submitted"
    m = agent.messages
    assert model.query_text_inputs[0][:-1] == m[:6]
    assert "summary" in model.query_text_inputs[0][-1]["content"]
    assert m[6]["extra"]["compaction"]["replaced_messages"] == [2, 6]
    assert "Summary of the work so far." in m[6]["content"]
    assert model.queried[2] == m[:2] + [m[6]]
    assert model.query_text_inputs[1][:-1] == m[:2] + m[6:9]  # second compaction starts from the first summary
    assert m[9]["extra"]["compaction"]["replaced_messages"] == [6, 9]
    assert model.queried[3] == m[:2] + [m[9]]
    assert agent.serialize()["info"]["context"] == {"start": 9, "n_compactions": 2}
    assert agent.n_calls == 6  # 4 steps + 2 summaries
    assert agent.cost == 6.0


@pytest.mark.parametrize(("step_limit", "cost_limit"), [(2, 0), (0, 2.0)])
def test_summary_exhausts_budget(agent_config, step_limit, cost_limit):
    model = make_model([("echo a", 950), (SUBMIT, 300)])
    config = agent_config | {"step_limit": step_limit, "cost_limit": cost_limit}
    agent = DefaultAgent(model, LocalEnvironment(), **config)
    assert agent.run("task")["exit_status"] == "LimitsExceeded"
    assert len(model.queried) == len(model.query_text_inputs) == 1
    assert agent.n_calls == 2
    assert agent.cost == 2.0
