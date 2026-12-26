import base64
import copy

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


@pytest.mark.parametrize(
    ("n_images", "text"),
    [
        (1, "x"),
        (1, "x" * 40_000),
        (2, "x" * 40_000),
        (0, f'<img src="data:image/png;base64,{"A" * 40_000}">'),  # printed as text, not sent as an image
    ],
)
def test_estimate_tokens_with_images(n_images, text):
    url = f"data:image/png;base64,{base64.b64encode(bytes(600_000)).decode()}"
    image = {"type": "image_url", "image_url": {"url": url}}
    message = {"role": "tool", "content": [{"type": "text", "text": text}, *[image] * n_images]}
    original = copy.deepcopy(message)
    assert len(text) // 4 < estimate_tokens(message) < len(text) // 4 + 100 + 5000 * n_images
    assert message == original
