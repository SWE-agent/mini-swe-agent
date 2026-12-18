import json

import pytest

from minisweagent.models.extra.roulette import RouletteModel
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.openrouter_model import OpenRouterModel
from minisweagent.models.requesty_model import RequestyModel


def test_litellm_context_window(tmp_path):
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "mswea-test-model": {"max_input_tokens": 1234, "litellm_provider": "openai", "mode": "chat"},
                "mswea-no-window-model": {"input_cost_per_token": 0, "litellm_provider": "openai", "mode": "chat"},
            }
        )
    )
    assert LitellmModel(model_name="mswea-test-model", litellm_model_registry=registry).context_window == 1234
    assert LitellmModel(model_name="mswea-test-model", context_window=99).context_window == 99
    for model_name in ["mswea-unknown-model", "mswea-no-window-model"]:
        with pytest.raises(ValueError, match="model.context_window"):
            LitellmModel(model_name=model_name).context_window


def test_explicit_and_combined_context_window():
    assert OpenRouterModel(model_name="mswea/unknown-model", context_window=99).context_window == 99
    assert RequestyModel(model_name="mswea/unknown-model", context_window=98).context_window == 98
    model_kwargs = [
        {"model_name": "a", "model_class": "deterministic", "outputs": [], "context_window": 300},
        {"model_name": "b", "model_class": "deterministic", "outputs": [], "context_window": 100},
    ]
    assert RouletteModel(model_kwargs=model_kwargs).context_window == 100
