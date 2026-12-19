import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.context import get_context_manager
from minisweagent.context._utils import estimate_tokens
from minisweagent.context.truncate import find_truncation_start
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel
from tests.context.conftest import SUBMIT, make_model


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
    context = {"context_class": "truncate", "keep_ratio": 0.01}
    agent = DefaultAgent(model, LocalEnvironment(), **agent_config, context=context)
    assert agent.run("task")["exit_status"] == "Submitted"
    m = agent.messages
    assert model.queried[1] == m[:4]
    assert model.queried[2] == m[:2] + m[4:6]  # first turn dropped after the 950-token call
    assert model.queried[3] == m[:2] + m[4:8]  # no second truncation from the 200-token call
    assert model.queried[2][3]["tool_call_id"] == model.queried[2][2]["tool_calls"][0]["id"]
    assert agent.serialize()["info"]["context"] == {"start": 4, "n_truncations": 1}


def test_truncate_reserves_space_for_system_and_task():
    """All three turns fit in 850 tokens alone, but only two fit alongside the system prompt and task."""
    turns = [("printf '%0560d' 0", tokens) for tokens in (450, 650, 850)]
    model = make_model([*turns, (SUBMIT, 300)])
    agent = DefaultAgent(
        model,
        LocalEnvironment(),
        system_template="s" * 800,
        instance_template="{{ task }}",
        context={"context_class": "truncate", "keep_ratio": 0.85},
        cost_limit=4,
    )
    assert agent.run("t" * 800)["exit_status"] == "Submitted"
    assert model.queried[3] == agent.messages[:2] + agent.messages[4:8]


def test_truncate_triggered_by_large_observation(agent_config):
    """The last call was below the threshold, but the observation since then pushes the context over it."""
    model = make_model([("echo a", 100), ("head -c 4000 /dev/zero | tr '\\0' x", 500), (SUBMIT, 300)])
    context = {"context_class": "truncate", "keep_ratio": 0.01}
    agent = DefaultAgent(model, LocalEnvironment(), **agent_config, context=context)
    assert agent.run("task")["exit_status"] == "Submitted"
    assert model.queried[2] == agent.messages[:2] + agent.messages[4:6]
    assert agent.context.n_truncations == 1


def test_invalid_context_config():
    with pytest.raises(ValueError):
        get_context_manager({"context_class": "does_not_exist"})


@pytest.mark.parametrize("context_class", ["truncate", "compact"])
def test_unknown_context_window(agent_config, context_class):
    model = LitellmModel(model_name="mswea-unknown-model")
    agent = DefaultAgent(model, LocalEnvironment(), **agent_config, context={"context_class": context_class})
    with pytest.raises(ValueError, match="model.context_window"):
        agent.run("task")
