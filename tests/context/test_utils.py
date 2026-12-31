import pytest

from minisweagent.context._utils import estimate_context_tokens, estimate_tokens, get_total_tokens


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ({"object": "response", "usage": {"total_tokens": 5}}, 5),
        ({"role": "assistant", "extra": {"response": {"usage": {"total_tokens": 7}}}}, 7),
        ({"role": "assistant", "extra": {"response": {"usage": None}}}, None),
        ({"role": "assistant", "extra": {}}, None),
        ({"role": "user", "extra": {"response": "unserializable response repr"}}, None),
    ],
)
def test_get_total_tokens(message, expected):
    assert get_total_tokens(message) == expected


def test_estimate_context_tokens():
    response = {"role": "assistant", "content": "a", "extra": {"response": {"usage": {"total_tokens": 100}}}}
    observation = {"role": "tool", "content": "x" * 400}
    assert estimate_context_tokens([{"role": "user", "content": "task"}]) is None
    assert estimate_context_tokens([{"role": "user"}, response]) == 100
    assert estimate_context_tokens([{"role": "user"}, response, observation]) == 100 + estimate_tokens(observation)
    assert estimate_context_tokens([response, observation, {"role": "assistant"}]) is None  # latest has no usage
