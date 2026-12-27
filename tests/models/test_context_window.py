import json

import pytest

from minisweagent.models.extra.roulette import RouletteModel
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.openrouter_model import OpenRouterModel, _get_context_window
from minisweagent.models.portkey_model import PortkeyModel
from minisweagent.models.portkey_response_model import PortkeyResponseAPIModel
from minisweagent.models.requesty_model import RequestyModel

PORTKEY_KWARGS = {"model_name": "@provider/model", "litellm_model_name_override": "mswea-test-model"}


@pytest.mark.parametrize(
    ("model_class", "kwargs"),
    [
        (LitellmModel, {"model_name": "mswea-test-model"}),
        (PortkeyModel, PORTKEY_KWARGS),
        (PortkeyResponseAPIModel, PORTKEY_KWARGS),
    ],
)
def test_registry_context_window(tmp_path, monkeypatch, model_class, kwargs):
    monkeypatch.setenv("PORTKEY_API_KEY", "test-key")
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "mswea-test-model": {"max_input_tokens": 1234, "litellm_provider": "openai", "mode": "chat"},
                "mswea-no-window-model": {"input_cost_per_token": 0, "litellm_provider": "openai", "mode": "chat"},
            }
        )
    )
    assert model_class(**kwargs, litellm_model_registry=registry).context_window == 1234
    assert model_class(**kwargs, context_window=99).context_window == 99
    for model_name in ["mswea-unknown-model", "mswea-no-window-model"]:
        with pytest.raises(ValueError, match="model.context_window"):
            model_class(model_name=model_name).context_window


@pytest.mark.parametrize(
    ("model_class", "model_name", "context_window"),
    [
        (OpenRouterModel, "openai/gpt-5", 272_000),  # max prompt tokens, less than the 400k context length
        (RequestyModel, "openai/gpt-4o-mini", 128_000),
    ],
)
def test_api_context_window(model_class, model_name, context_window):
    """Uses the public models APIs of OpenRouter and Requesty."""
    assert model_class(model_name=model_name).context_window == context_window
    assert model_class(model_name=model_name, context_window=99).context_window == 99
    with pytest.raises(ValueError, match="model.context_window"):
        model_class(model_name="mswea/unknown-model").context_window


def test_openrouter_context_window_with_allowed_providers():
    endpoints = [
        {"tag": "alpha/fp8/us", "provider_name": "Alpha AI", "context_length": 8192, "max_prompt_tokens": 4096},
        {"tag": "alpha/fp16", "provider_name": "Alpha AI", "context_length": 8192},
        {"tag": "alpha-fast", "context_length": 32768},
        {"provider_name": "Beta", "context_length": 16384},
    ]
    assert _get_context_window(endpoints, None) == 32768
    assert _get_context_window(endpoints, ["alpha"]) == 8192
    assert _get_context_window(endpoints, ["Alpha AI"]) == 8192
    assert _get_context_window(endpoints, ["alpha/fp8"]) == 4096
    assert _get_context_window(endpoints, ["alpha/fp8/us"]) == 4096
    assert _get_context_window(endpoints, ["alpha", "Beta"]) == 16384
    with pytest.raises(ValueError):
        _get_context_window(endpoints, ["unknown"])


def test_roulette_context_window():
    model_kwargs = [
        {"model_name": "a", "model_class": "deterministic", "outputs": [], "context_window": 300},
        {
            "model_name": "b",
            "model_class": "minisweagent.models.test_models.DeterministicResponseAPIToolcallModel",
            "outputs": [],
        },
    ]
    assert RouletteModel(model_kwargs=model_kwargs).context_window == 300
