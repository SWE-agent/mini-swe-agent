import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from tests.context.conftest import SUBMIT, RecordingToolcallModel, make_model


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


@pytest.mark.parametrize(
    ("raw_response", "compacted"),
    [
        ({"choices": [{"finish_reason": "length"}]}, False),
        ({"choices": [{"finish_reason": "stop"}]}, True),
        ({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}, False),
        ({"status": "completed"}, True),
    ],
)
def test_compaction_respects_summary_finish_reason(agent_config, raw_response, compacted):
    class SummaryModel(RecordingToolcallModel):
        def query_text(self, messages: list[dict]) -> dict:
            reply = super().query_text(messages)
            reply["extra"]["response"] = raw_response
            return reply

    model = SummaryModel(**make_model([("echo evidence", 950), (SUBMIT, 100)]).config.model_dump())
    agent = DefaultAgent(model, LocalEnvironment(), **agent_config)
    assert agent.run("task")["exit_status"] == "Submitted"
    if compacted:
        assert model.queried[1] == agent.messages[:2] + [agent.messages[4]]
        assert "compaction" in agent.messages[4]["extra"]
    else:
        assert model.queried[1] == model.query_text_inputs[0][:-1]
        assert agent.serialize()["info"]["context"] == {"start": 2, "n_compactions": 0}
    assert agent.n_calls == 3
    assert agent.cost == 3.0
