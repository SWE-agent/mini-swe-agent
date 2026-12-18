import copy

import pytest

from minisweagent.models import get_model
from minisweagent.models.utils.cache_control import set_cache_control


@pytest.mark.parametrize(("last_message", "cache_index"), [(True, 1), (False, 2)])
def test_prepare_tool_call_without_content(last_message, cache_index):
    model = get_model("anthropic/claude-sonnet-4-5", config={"model_class": "openrouter"})
    call = {
        "role": "assistant",
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"pwd"}'}}
        ],
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
        "extra": {"cost": 0.01},
    }
    messages = [{"role": "user", "content": "Inspect the checkout"}, call]
    if not last_message:
        messages.append({"role": "tool", "tool_call_id": "call_1", "content": "/checkout"})
    original = copy.deepcopy(messages)
    prepared = model._prepare_messages_for_api(messages)
    assert prepared[1]["tool_calls"] == call["tool_calls"]
    assert "content" not in prepared[1]
    assert "extra" not in prepared[1]
    assert ("cache_control" in prepared[1]) is last_message
    assert prepared[cache_index]["cache_control"] == {"type": "ephemeral"}
    assert messages == original


def test_disabled_cache_leaves_missing_content_unchanged():
    messages = [{"role": "assistant", "tool_calls": [{"id": "call_1"}]}]
    assert set_cache_control(messages, mode=None) is messages
