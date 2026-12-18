from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from tests.context.conftest import SUBMIT, make_model


def test_compact(agent_config):
    model = make_model([("echo a", 100), ("echo b", 950), ("echo c", 950), (SUBMIT, 300)])
    agent = DefaultAgent(
        model, LocalEnvironment(), **agent_config, context={"context_class": "compact", "context_window": 1000}
    )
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
