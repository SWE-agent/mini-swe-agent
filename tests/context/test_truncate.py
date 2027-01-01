import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.context import get_context_manager
from minisweagent.context._utils import estimate_tokens
from minisweagent.context.truncate import find_truncation_start
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import FormatError, UserInterruption
from minisweagent.models.litellm_model import LitellmModel
from tests.context.conftest import SUBMIT, RecordingToolcallModel, make_model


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


@pytest.mark.parametrize(
    ("exc_cls", "interrupt_type"),
    [(FormatError, "FormatError"), (UserInterruption, "UserInterruption")],
)
def test_truncate_does_not_retruncate_on_stale_usage_after_interrupt(agent_config, exc_cls, interrupt_type):
    """After truncating, a small interrupt before the next assistant message must not re-read stale usage."""
    base_model = make_model([("echo a", 100), ("echo b", 400), ("echo c", 1850), ("echo d", 1850), (SUBMIT, 300)])

    class InterruptingModel(RecordingToolcallModel):
        def query(self, messages: list[dict], **kwargs) -> dict:
            if len(self.queried) == 3:
                self.queried.append(messages)
                raise exc_cls(
                    {"role": "user", "content": "interrupt " * 80, "extra": {"interrupt_type": interrupt_type}}
                )
            return super().query(messages, **kwargs)

    model = InterruptingModel(outputs=base_model.config.outputs, context_window=2000)

    # Budget of 150 tokens keeps turns 2 and 3 while dropping turn 1; turns 2 + 3 + the interrupt
    # exceed 150 (so stale 1850 usage would wrongly drop turn 2) while total tokens stay below 1800.
    agent = DefaultAgent(
        model, LocalEnvironment(), **agent_config, context={"context_class": "truncate", "keep_ratio": 0.075}
    )
    assert agent.run("task")["exit_status"] == "Submitted"
    m = agent.messages

    assert model.queried[3] == m[:2] + m[4:8]
    assert model.queried[4] == m[:2] + m[4:9]
    assert agent.context.n_truncations == 2


@pytest.mark.parametrize(
    ("exc_cls", "interrupt_type"),
    [(FormatError, "FormatError"), (UserInterruption, "UserInterruption")],
)
def test_truncate_still_truncates_on_giant_interrupt_after_truncation(agent_config, exc_cls, interrupt_type):
    """After truncating, a giant interrupt pushing messages over threshold must still trigger truncation."""
    base_model = make_model([("echo a", 100), ("echo b", 400), ("echo c", 1850), (SUBMIT, 300)])

    class InterruptingModel(RecordingToolcallModel):
        def query(self, messages: list[dict], **kwargs) -> dict:
            if len(self.queried) == 3:
                self.queried.append(messages)
                raise exc_cls(
                    {"role": "user", "content": "interrupt " * 400, "extra": {"interrupt_type": interrupt_type}}
                )
            return super().query(messages, **kwargs)

    model = InterruptingModel(outputs=base_model.config.outputs, context_window=2000)
    agent = DefaultAgent(
        model, LocalEnvironment(), **agent_config, context={"context_class": "truncate", "keep_ratio": 0.075}
    )
    assert agent.run("task")["exit_status"] == "Submitted"
    m = agent.messages

    assert model.queried[3] == m[:2] + m[4:8]
    assert model.queried[4] == m[:2] + m[6:9]
    assert agent.context.n_truncations == 2
