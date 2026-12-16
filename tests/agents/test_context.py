from pathlib import Path

import pytest
import yaml

from minisweagent.agents.context import estimate_tokens, find_truncation_start, get_total_tokens
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_response_model import LitellmResponseModel
from minisweagent.models.test_models import (
    DeterministicResponseAPIToolcallModel,
    DeterministicToolcallModel,
    make_toolcall_output,
)

SUBMIT = "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'"


class RecordingToolcallModel(DeterministicToolcallModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.queried: list[list[dict]] = []

    def query(self, messages: list[dict], **kwargs) -> dict:
        self.queried.append(messages)
        return super().query(messages, **kwargs)


def make_model(commands_and_tokens: list[tuple[str, int]]) -> RecordingToolcallModel:
    outputs = []
    for i, (command, tokens) in enumerate(commands_and_tokens):
        tool_call = {"id": f"call_{i}", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
        output = make_toolcall_output(None, [tool_call], [{"command": command, "tool_call_id": f"call_{i}"}])
        output["extra"]["response"] = {"usage": {"total_tokens": tokens}}
        outputs.append(output)
    return RecordingToolcallModel(outputs=outputs)


@pytest.fixture
def agent_config():
    return yaml.safe_load(Path("src/minisweagent/config/mini.yaml").read_text())["agent"] | {
        "context_window": 1000,
        "cost_limit": 0,
    }


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ({"object": "response", "usage": {"total_tokens": 5}}, 5),
        ({"role": "assistant", "extra": {"response": {"usage": {"total_tokens": 7}}}}, 7),
        ({"role": "assistant", "extra": {}}, None),
        ({"role": "user", "extra": {"response": "unserializable response repr"}}, None),
    ],
)
def test_get_total_tokens(message, expected):
    assert get_total_tokens(message) == expected


def test_find_truncation_start():
    def turn(i):
        return [{"role": "assistant", "content": f"step {i} " * 20}, {"role": "tool", "content": f"output {i} " * 20}]

    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}, *turn(1), *turn(2), *turn(3)]
    last_turn = sum(estimate_tokens(m) for m in messages[6:])
    two_turns = sum(estimate_tokens(m) for m in messages[4:])
    assert find_truncation_start(messages, 2, 0) == 6  # always keeps the latest turn
    assert find_truncation_start(messages, 2, last_turn) == 6
    assert find_truncation_start(messages, 2, two_turns) == 4
    assert find_truncation_start(messages, 2, 10**9) is None  # everything fits, nothing to drop
    assert find_truncation_start(messages, 6, 0) is None  # already truncated as far as possible
    assert find_truncation_start(messages, 0, 0) == 6  # never cuts into system prompt / task


def test_truncate(agent_config):
    model = make_model([("echo a", 100), ("echo b", 950), ("echo c", 200), (SUBMIT, 300)])
    agent = DefaultAgent(
        model, LocalEnvironment(), **agent_config, context_strategy="truncate", truncate_keep_ratio=0.01
    )
    assert agent.run("task")["exit_status"] == "Submitted"
    m = agent.messages
    assert model.queried[1] == m[:4]
    assert model.queried[2] == m[:2] + m[4:6]  # first turn dropped after the 950-token call
    assert model.queried[3] == m[:2] + m[4:8]  # no second truncation from the same 950-token call
    assert model.queried[2][3]["tool_call_id"] == model.queried[2][2]["tool_calls"][0]["id"]
    assert agent.serialize()["info"]["context_management"] == {
        "strategy": "truncate",
        "n_truncations": 1,
        "n_compactions": 0,
        "context_start": 4,
    }


def test_compact(agent_config):
    model = make_model([("echo a", 100), ("echo b", 950), ("echo c", 950), (SUBMIT, 300)])
    agent = DefaultAgent(model, LocalEnvironment(), **agent_config, context_strategy="compact")
    assert agent.run("task")["exit_status"] == "Submitted"
    m = agent.messages
    assert model.summarize_inputs[0][:-1] == m[:6]
    assert "summary" in model.summarize_inputs[0][-1]["content"]
    assert m[6]["extra"]["compaction"]["replaced_messages"] == [2, 6]
    assert "Summary of the work so far." in m[6]["content"]
    assert model.queried[2] == m[:2] + [m[6]]
    assert model.summarize_inputs[1][:-1] == m[:2] + m[6:9]  # second compaction starts from the first summary
    assert m[9]["extra"]["compaction"]["replaced_messages"] == [6, 9]
    assert model.queried[3] == m[:2] + [m[9]]
    assert agent.n_compactions == 2
    assert agent.cost == 6.0  # 4 steps + 2 summaries


@pytest.mark.parametrize(
    ("strategy", "context_window", "model"),
    [
        ("truncate", 0, DeterministicToolcallModel(outputs=[])),
        ("compact", 1000, DeterministicResponseAPIToolcallModel(outputs=[])),
        ("compact", 1000, LitellmResponseModel(model_name="gpt-5")),
    ],
)
def test_invalid_context_config(agent_config, strategy, context_window, model):
    with pytest.raises(ValueError):
        DefaultAgent(
            model, LocalEnvironment(), **agent_config | {"context_window": context_window}, context_strategy=strategy
        )
