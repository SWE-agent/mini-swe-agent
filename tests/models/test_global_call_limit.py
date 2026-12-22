from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from litellm import ModelResponse

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import FormatError
from minisweagent.models import GLOBAL_MODEL_STATS, GlobalModelStats
from minisweagent.models.litellm_model import LitellmModel


class SyntheticLitellmModel(LitellmModel):
    def __init__(self, on_call: Callable[[], None] | None = None, *, include_tool: bool = True):
        super().__init__(model_name="gpt-4", litellm_model_registry=None)
        self.on_call = on_call
        self.include_tool = include_tool
        self.provider_calls = 0

    def _query(self, messages: list[dict[str, str]], **kwargs) -> ModelResponse:
        self.provider_calls += 1
        if self.on_call is not None:
            self.on_call()
        tool_call = {
            "id": "call-fixture",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command": "echo fixture"}'},
        }
        return ModelResponse(
            model=self.config.model_name,
            choices=[
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "fixture response",
                        "tool_calls": [tool_call] if self.include_tool else [],
                    },
                },
            ],
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )


@pytest.mark.parametrize(("limit", "allowed_calls"), [(1, 1), (2, 2), (0, 3)])
def test_last_allowed_response_is_available(reset_global_stats, monkeypatch, limit, allowed_calls):
    monkeypatch.setattr(GLOBAL_MODEL_STATS, "call_limit", limit)
    model = SyntheticLitellmModel()

    for _ in range(allowed_calls):
        assert model.query([])["extra"]["actions"] == [{"command": "echo fixture", "tool_call_id": "call-fixture"}]
    if limit:
        with pytest.raises(RuntimeError, match="Global cost/call limit exceeded"):
            model.query([])

    assert model.provider_calls == GLOBAL_MODEL_STATS.n_calls == allowed_calls


def test_compaction_cannot_query_after_last_allowed_action(reset_global_stats, monkeypatch):
    monkeypatch.setattr(GLOBAL_MODEL_STATS, "call_limit", 1)
    model = SyntheticLitellmModel()
    model.config.context_window = 2
    agent = DefaultAgent(model, LocalEnvironment(), system_template="", instance_template="")
    agent.add_messages(
        model.format_message(role="system", content=""),
        model.format_message(role="user", content="task"),
    )
    assert agent.query()["content"] == "fixture response"

    with pytest.raises(RuntimeError, match="Global cost/call limit exceeded"):
        agent.query()

    assert model.provider_calls == GLOBAL_MODEL_STATS.n_calls == 1


def test_concurrent_queries_share_the_last_slot(reset_global_stats, monkeypatch):
    monkeypatch.setattr(GLOBAL_MODEL_STATS, "call_limit", 1)
    started = Event()
    release = Event()

    def wait_for_other_query():
        started.set()
        assert release.wait(timeout=10)

    first = SyntheticLitellmModel(on_call=wait_for_other_query)
    second = SyntheticLitellmModel()
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = executor.submit(first.query, [])
        try:
            assert started.wait(timeout=10)
            with pytest.raises(RuntimeError, match="Global cost/call limit exceeded"):
                second.query([])
            assert second.provider_calls == 0
        finally:
            release.set()
        assert pending.result(timeout=10)["content"] == "fixture response"

    assert first.provider_calls == GLOBAL_MODEL_STATS.n_calls == 1


def test_failed_query_releases_its_slot(reset_global_stats, monkeypatch):
    monkeypatch.setattr(GLOBAL_MODEL_STATS, "call_limit", 1)
    monkeypatch.setenv("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "1")

    def fail():
        raise RuntimeError("synthetic provider failure")

    with pytest.raises(RuntimeError, match="synthetic provider failure"):
        SyntheticLitellmModel(on_call=fail).query([])
    assert GLOBAL_MODEL_STATS.n_calls == 0
    assert GLOBAL_MODEL_STATS.cost == 0.0
    assert SyntheticLitellmModel().query([])["content"] == "fixture response"
    assert GLOBAL_MODEL_STATS.n_calls == 1


def test_transport_retry_uses_the_same_slot(reset_global_stats, monkeypatch):
    monkeypatch.setattr(GLOBAL_MODEL_STATS, "call_limit", 1)
    monkeypatch.setenv("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "2")
    failures = iter([True, False])

    def fail_once():
        if next(failures):
            raise RuntimeError("synthetic retryable error")

    model = SyntheticLitellmModel(on_call=fail_once)
    assert model.query([])["content"] == "fixture response"
    assert model.provider_calls == 2
    assert GLOBAL_MODEL_STATS.n_calls == 1


def test_last_response_format_error_retains_cost_and_payload(reset_global_stats, monkeypatch):
    monkeypatch.setattr(GLOBAL_MODEL_STATS, "call_limit", 1)
    model = SyntheticLitellmModel(include_tool=False)

    with pytest.raises(FormatError) as error:
        model.query([])
    extra = error.value.messages[0]["extra"]
    assert extra["response"]["choices"][0]["message"]["content"] == "fixture response"
    assert extra["cost"] == GLOBAL_MODEL_STATS.cost > 0
    assert model.provider_calls == GLOBAL_MODEL_STATS.n_calls == 1


def test_direct_add_enforces_call_and_cost_boundaries(monkeypatch):
    monkeypatch.setenv("MSWEA_GLOBAL_CALL_LIMIT", "2")
    monkeypatch.setenv("MSWEA_GLOBAL_COST_LIMIT", "0.25")
    stats = GlobalModelStats()

    stats.add(0.25)
    with pytest.raises(RuntimeError, match=r"\$0\.5000 / 2"):
        stats.add(0.25)
    with pytest.raises(RuntimeError, match=r"\$0\.5000 / 2"):
        stats.add(0.25)
    assert (stats.n_calls, stats.cost) == (2, 0.5)
