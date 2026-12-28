from unittest.mock import patch

import pytest
from tenacity import Retrying, stop_after_attempt, wait_none

from minisweagent.exceptions import FormatError
from minisweagent.models.openrouter_model import OpenRouterAPIError, OpenRouterModel
from minisweagent.models.openrouter_response_model import OpenRouterResponseModel
from minisweagent.models.openrouter_textbased_model import OpenRouterTextbasedModel
from minisweagent.models.requesty_model import RequestyAPIError, RequestyModel


@pytest.mark.parametrize(
    ("model_class", "error"), [(OpenRouterModel, OpenRouterAPIError), (RequestyModel, RequestyAPIError)]
)
@pytest.mark.parametrize(
    ("response",),  # noqa: PT006
    [
        ({"error": {"message": "Provider returned an error"}},),
        ({"choices": []},),
        ({"choices": [{}]},),
        ({"choices": [{"message": None}]},),
        ({"error": {"message": "failed"}, "choices": [{"message": {}}]},),
        ({"choices": "invalid"},),
        ([],),
    ],
)
def test_rejects_invalid_chat_completion(model_class, error, response) -> None:
    model = model_class(model_name="test/model")

    with pytest.raises(error, match="Invalid chat completion response"):
        model._validate_response(response)


@pytest.mark.parametrize(
    ("response",),  # noqa: PT006
    [
        (None,),
        ({"error": {"message": "failed"}, "output": []},),
        ({"status": "failed", "output": []},),
        ({"output": "invalid"},),
        ({"output": [None]},),
        ({"output": [{}]},),
    ],
)
def test_openrouter_rejects_invalid_responses_api_output(response) -> None:
    with pytest.raises(OpenRouterAPIError):
        OpenRouterResponseModel(model_name="test/model")._validate_response(response)


def test_openrouter_keeps_truncation_as_format_error() -> None:
    model = OpenRouterResponseModel(model_name="test/model", format_error_template="{{ finish_reason }}")
    response = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": []}
    model._validate_response(response)
    with pytest.raises(FormatError) as exc:
        model._parse_actions(response)
    assert exc.value.messages[0]["content"][0]["text"] == "length"


def test_openrouter_text_missing_content_is_format_error() -> None:
    model = OpenRouterTextbasedModel(model_name="test/model", format_error_template="{{ finish_reason }}")
    with pytest.raises(FormatError) as exc:
        model._parse_actions({"choices": [{"message": {}, "finish_reason": "length"}]})
    assert exc.value.messages[0]["content"] == "length"


def test_openrouter_model_retries_invalid_chat_completion() -> None:
    model = OpenRouterModel(model_name="test/model")
    valid_response = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {"id": "call_1", "function": {"name": "bash", "arguments": '{"command": "echo ok"}'}}
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"cost": 0.1},
    }

    with (
        patch.object(model, "_query", side_effect=[{"error": {"message": "temporary error"}}, valid_response]) as query,
        patch(
            "minisweagent.models.openrouter_model.retry",
            return_value=Retrying(stop=stop_after_attempt(2), wait=wait_none(), reraise=True),
        ),
    ):
        assert model.query([{"role": "user", "content": "hello"}])["extra"]["response"] == valid_response

    assert query.call_count == 2
