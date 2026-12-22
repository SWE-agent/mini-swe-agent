from unittest.mock import MagicMock, patch

from minisweagent.models.litellm_response_model import LitellmResponseModel


def _mock_response_with_aliased_field(output_items_by_alias):
    """Build a mock whose model_dump() mimics a real Pydantic model with a field alias:
    the aliased wire key (e.g. "async") is used only when by_alias=True, otherwise the
    Python field name (e.g. "async_") leaks through."""
    mock_response = MagicMock()
    mock_response.output = output_items_by_alias

    def model_dump(*, by_alias=False, **kwargs):
        if by_alias:
            return {"id": "resp_1", "output": output_items_by_alias}
        unaliased_items = []
        for item in output_items_by_alias:
            item = dict(item)
            if "async" in item:
                item["async_"] = item.pop("async")
            unaliased_items.append(item)
        return {"id": "resp_1", "output": unaliased_items}

    mock_response.model_dump.side_effect = model_dump
    return mock_response


class TestLitellmResponseModel:
    @patch("minisweagent.models.litellm_response_model.litellm.responses")
    @patch("minisweagent.models.litellm_response_model.litellm.completion_cost")
    def test_flattened_output_uses_wire_alias_not_python_field_name(self, mock_cost, mock_responses):
        """Regression test: a tool-call output item flattened back into history for the next
        turn must use the API's wire key ("async"), not litellm's Python-safe field name
        ("async_"). Resending "async_" gets the real OpenAI Responses API to reject the
        request with `Unknown parameter: 'input[N].async_'`."""
        output_item = {
            "type": "function_call",
            "call_id": "call_1",
            "name": "bash",
            "arguments": '{"command": "echo test"}',
            "async": None,
            "status": "completed",
        }
        mock_responses.return_value = _mock_response_with_aliased_field([output_item])
        mock_cost.return_value = 0.001

        model = LitellmResponseModel(model_name="gpt-6-astra")
        result = model.query([{"role": "user", "content": "test"}])

        flattened_output = result["output"]
        assert flattened_output == [output_item]
        for item in flattened_output:
            assert "async_" not in item, "flattened output item must not leak the Python field name 'async_'"

    @patch("minisweagent.models.litellm_response_model.litellm.responses")
    @patch("minisweagent.models.litellm_response_model.litellm.completion_cost")
    def test_second_turn_input_resends_wire_alias(self, mock_cost, mock_responses):
        """End-to-end: a response-shaped message from turn 1, once flattened by
        _prepare_messages_for_api and resent as turn-2 input, must carry "async", never "async_"."""
        output_item = {
            "type": "function_call",
            "call_id": "call_1",
            "name": "bash",
            "arguments": '{"command": "echo test"}',
            "async": None,
        }
        mock_responses.return_value = _mock_response_with_aliased_field([output_item])
        mock_cost.return_value = 0.001

        model = LitellmResponseModel(model_name="gpt-6-astra")
        first_result = model.query([{"role": "user", "content": "test"}])

        turn_2_messages = [
            {"role": "user", "content": "test"},
            first_result,
            {"type": "function_call_output", "call_id": "call_1", "output": "test"},
        ]
        model.query(turn_2_messages)

        second_call_input = mock_responses.call_args.kwargs["input"]
        for item in second_call_input:
            assert "async_" not in item, "turn-2 input must not resend the Python field name 'async_'"
