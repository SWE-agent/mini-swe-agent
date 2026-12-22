from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from tests.context.conftest import SUBMIT, make_model


def test_compact(agent_config):
    model = make_model([("echo a", 100), ("echo b", 9500), ("echo c", 9500), (SUBMIT, 300)])
    model.config.context_window = 10000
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


def test_compact_overflow(agent_config):
    model = make_model([("echo a", 100), ("printf '%1200s' b", 800), ("echo c", 950), (SUBMIT, 300)])
    agent = DefaultAgent(model, LocalEnvironment(), **agent_config)
    assert agent.run("task")["exit_status"] == "Submitted"
    m = agent.messages
    assert model.query_text_inputs[0][:-1] == m[:4]
    assert m[6]["extra"]["compaction"]["replaced_messages"] == [2, 4]
    assert model.queried[2] == m[:2] + m[4:7]
    # This time only the summary prompt pushes the request over the window.
    assert model.query_text_inputs[1][:-1] == m[:2] + m[4:7]
    assert m[9]["extra"]["compaction"]["replaced_messages"] == [4, 7]
    assert model.queried[3] == m[:2] + m[7:10]
