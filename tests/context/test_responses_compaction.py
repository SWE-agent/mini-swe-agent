from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models import GLOBAL_MODEL_STATS
from minisweagent.models.test_models import DeterministicResponseAPIToolcallModel, make_response_api_output


def test_response_api_model_supports_default_compaction(agent_config, reset_global_stats, tmp_path):
    first = make_response_api_output(None, [{"command": "echo observation", "tool_call_id": "call_1"}])
    first["usage"] = {"total_tokens": 950}
    final = make_response_api_output(
        None, [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "tool_call_id": "call_2"}]
    )
    model = DeterministicResponseAPIToolcallModel(
        outputs=[first, final], context_window=1000, query_text_output="Summary of the observation."
    )
    agent = DefaultAgent(model, LocalEnvironment(cwd=str(tmp_path)), **agent_config)
    assert agent.run("task")["exit_status"] == "Submitted"
    assert agent.context.n_compactions == 1
    assert agent.n_calls == GLOBAL_MODEL_STATS.n_calls == 3
    assert agent.cost == GLOBAL_MODEL_STATS.cost == 3.0
    assert len(model.query_text_inputs) == 1
    request = model.query_text_inputs[0]
    assert request[2]["object"] == "response"
    assert request[3]["type"] == "function_call_output"
    assert request[3]["call_id"] == "call_1"
    assert "observation" in request[3]["output"]
    summary = agent.messages[4]
    assert summary["type"] == "message"
    assert summary["role"] == "user"
    assert "Summary of the observation." in summary["content"][0]["text"]
    assert summary["extra"]["compaction"]["replaced_messages"] == [2, 4]
