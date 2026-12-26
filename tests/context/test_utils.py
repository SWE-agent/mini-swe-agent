import pytest

from minisweagent.context._utils import estimate_context_tokens, estimate_tokens, get_total_tokens


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ({"object": "response", "usage": {"total_tokens": 5}}, 5),
        ({"role": "assistant", "extra": {"response": {"usage": {"total_tokens": 7}}}}, 7),
        ({"object": "response", "usage": {"input_tokens": 92, "output_tokens": 0}}, 92),
        ({"object": "response", "usage": {"input_tokens": 92}}, None),
        ({"object": "response", "usage": {"total_tokens": 120, "input_tokens": 90, "output_tokens": 10}}, 120),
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


@pytest.mark.parametrize("total_tokens", [None, 0])
def test_estimate_context_tokens_with_split_usage(total_tokens):
    usage = {"total_tokens": total_tokens, "prompt_tokens": 900, "completion_tokens": 50}
    response = {"role": "assistant", "extra": {"response": {"usage": usage}}}
    observation = {"role": "tool", "content": "next result"}
    assert estimate_context_tokens([response, observation]) == 950 + estimate_tokens(observation)
