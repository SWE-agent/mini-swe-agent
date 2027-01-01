import pytest

from minisweagent.models import get_model
from minisweagent.models.litellm_response_model import LitellmResponseModel


@pytest.mark.parametrize(("shortcut", "responses"), [("xindu", True), ("xindu_chat", False)])
def test_xindu_connection(monkeypatch: pytest.MonkeyPatch, shortcut: str, responses: bool) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-key")
    monkeypatch.setenv("XINDU_API_KEY", "   ")
    config = {"model_class": shortcut, "model_name": "gpt-6.3-astra"}
    with pytest.raises(ValueError, match="XINDU_API_KEY"):
        get_model(config=config)
    monkeypatch.setenv("XINDU_API_KEY", "test-xindu-key")
    model = get_model(config=config)
    assert isinstance(model, LitellmResponseModel) is responses
    assert model.config.model_name == config["model_name"]
    assert "test-xindu-key" not in str(model.serialize())
    with pytest.raises(ValueError, match="connection overrides"):
        get_model(config=config | {"model_kwargs": {"base_url": "https://example.invalid"}})
