import base64
import json
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from minisweagent.agents.default import DefaultAgent
from minisweagent.agents.interactive import InteractiveAgent
from minisweagent.context.compact import CompactContext
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import FormatError
from minisweagent.models.litellm_model import LitellmModel, LitellmModelConfig
from minisweagent.models.litellm_response_model import LitellmResponseModel
from minisweagent.models.test_models import DeterministicResponseAPIToolcallModel, DeterministicToolcallModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL, parse_toolcall_actions
from minisweagent.models.utils.actions_toolcall_response import BASH_TOOL_RESPONSE_API, parse_toolcall_actions_response
from minisweagent.models.utils.view_image import VIEW_IMAGE_TOOL, VIEW_IMAGE_TOOL_RESPONSE_API, make_view_image_action
from minisweagent.run.mini import app

_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _chat_tc(name: str, arguments: str, call_id: str = "call_1"):
    tc = MagicMock()
    tc.function.name, tc.function.arguments, tc.id = name, arguments, call_id
    return tc


def _mock_chat_resp(tool_calls):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.tool_calls = tool_calls
    resp.choices[0].message.model_dump.return_value = {"role": "assistant", "content": None}
    resp.choices[0].finish_reason = "tool_calls"
    resp.model_dump.return_value = {}
    return resp


def _mock_responses_resp(output):
    resp = MagicMock()
    resp.output, resp.status = output, "completed"
    resp.model_dump.return_value = {"object": "response", "output": output}
    return resp


@patch("minisweagent.models.litellm_model.litellm.completion")
@patch("minisweagent.models.litellm_response_model.litellm.responses")
@patch("minisweagent.models.litellm_model.litellm.completion_cost", return_value=0.001)
def test_opt_in_tool_registration(mock_cost, mock_responses, mock_completion):
    assert LitellmModelConfig(model_name="gpt-4").enable_view_image is False
    mock_completion.return_value = _mock_chat_resp([_chat_tc("bash", '{"command": "echo hi"}')])
    mock_responses.return_value = _mock_responses_resp(
        [{"type": "function_call", "call_id": "c1", "name": "bash", "arguments": '{"command": "echo hi"}'}]
    )

    LitellmModel(model_name="gpt-4").query([{"role": "user", "content": "hi"}])
    assert mock_completion.call_args.kwargs["tools"] == [BASH_TOOL]
    LitellmModel(model_name="gpt-4", enable_view_image=True).query([{"role": "user", "content": "hi"}])
    assert mock_completion.call_args.kwargs["tools"] == [BASH_TOOL, VIEW_IMAGE_TOOL]

    LitellmResponseModel(model_name="gpt-5").query([{"type": "message", "role": "user", "content": "hi"}])
    assert mock_responses.call_args.kwargs["tools"] == [BASH_TOOL_RESPONSE_API]
    LitellmResponseModel(model_name="gpt-5", enable_view_image=True).query(
        [{"type": "message", "role": "user", "content": "hi"}]
    )
    assert mock_responses.call_args.kwargs["tools"] == [BASH_TOOL_RESPONSE_API, VIEW_IMAGE_TOOL_RESPONSE_API]


def test_cli_view_image_flag():
    with (
        patch("minisweagent.run.mini.configure_if_first_time"),
        patch("minisweagent.run.mini.get_agent", return_value=MagicMock()),
        patch("minisweagent.run.mini.get_model") as mock_get_model,
        patch("minisweagent.run.mini.get_environment", return_value=MagicMock()),
        patch(
            "minisweagent.run.mini.get_config_from_spec",
            return_value={"agent": {"system_template": "s"}, "environment": {}, "model": {}},
        ),
    ):
        runner = CliRunner()
        assert runner.invoke(app, ["--task", "t", "--model", "gpt-4", "--view-image"]).exit_code == 0
        assert mock_get_model.call_args.kwargs["config"]["enable_view_image"] is True
        mock_get_model.reset_mock()
        assert runner.invoke(app, ["--task", "t", "--model", "gpt-4"]).exit_code == 0
        assert "enable_view_image" not in mock_get_model.call_args.kwargs["config"]


def test_parsing_disabled_vs_enabled():
    tc = _chat_tc("view_image", '{"path": "a.png"}')
    fc = {"type": "function_call", "call_id": "c1", "name": "view_image", "arguments": '{"path": "a.png"}'}

    with pytest.raises(FormatError):
        parse_toolcall_actions([tc], format_error_template="{{ error }}")
    with pytest.raises(FormatError):
        parse_toolcall_actions_response([fc], format_error_template="{{ error }}")

    chat_act = parse_toolcall_actions([tc], format_error_template="{{ error }}", enable_view_image=True)[0]
    resp_act = parse_toolcall_actions_response([fc], format_error_template="{{ error }}", enable_view_image=True)[0]
    assert chat_act["image_mime"] == "image/png" and chat_act["image_path"] == "a.png"
    assert resp_act["image_mime"] == "image/png" and resp_act["tool_call_id"] == "c1"

    with pytest.raises(FormatError):
        parse_toolcall_actions(
            [_chat_tc("view_image", "{}")], format_error_template="{{ error }}", enable_view_image=True
        )


def test_end_to_end_view_image_agents_and_errors(tmp_path):
    img = tmp_path / "shot.png"
    img.write_bytes(_TINY_PNG)
    expected_url = f"data:image/png;base64,{base64.b64encode(_TINY_PNG).decode('ascii')}"
    submit = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\necho ok"
    env = LocalEnvironment(cwd=str(tmp_path))

    # Missing file and unsupported extension fail cleanly with returncode != 0
    assert env.execute(make_view_image_action("missing.png", "v0"))["returncode"] != 0
    assert env.execute(make_view_image_action("notes.txt", "v0"))["returncode"] != 0

    # DefaultAgent + Responses API attaches input_image inside function_call_output
    r_agent = DefaultAgent(
        model=DeterministicResponseAPIToolcallModel(
            outputs=[
                {
                    "object": "response",
                    "output": [],
                    "extra": {"actions": [make_view_image_action("shot.png", "v1")], "cost": 0.1},
                },
                {
                    "object": "response",
                    "output": [],
                    "extra": {"actions": [{"command": submit, "tool_call_id": "b1"}], "cost": 0.1},
                },
            ]
        ),
        env=env,
        system_template="s",
        instance_template="{{task}}",
        context={"context_class": "full"},
    )
    assert r_agent.run("inspect")["exit_status"] == "Submitted"
    assert r_agent.messages[3]["output"][1] == {"type": "input_image", "image_url": expected_url}

    # InteractiveAgent + Chat Completions attaches follow-up user image_url message (and works with Anthropic cache_control)
    i_agent = InteractiveAgent(
        model=DeterministicToolcallModel(
            outputs=[
                {
                    "role": "assistant",
                    "content": "view",
                    "extra": {"actions": [make_view_image_action("shot.png", "v1")], "cost": 0.1},
                },
                {
                    "role": "assistant",
                    "content": "done",
                    "extra": {"actions": [{"command": submit, "tool_call_id": "b1"}], "cost": 0.1},
                },
            ]
        ),
        env=env,
        system_template="s",
        instance_template="{{task}}",
        mode="yolo",
        confirm_exit=False,
        context={"context_class": "full"},
    )
    assert i_agent.run("inspect")["exit_status"] == "Submitted"
    img_msg = i_agent.messages[4]
    assert img_msg == {"role": "user", "content": [{"type": "image_url", "image_url": {"url": expected_url}}]}
    prepared = LitellmModel(
        model_name="anthropic/claude-sonnet-4-5-20250929", enable_view_image=True, set_cache_control="default_end"
    )._prepare_messages_for_api([img_msg])
    assert prepared[0]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_compact_context_scrubs_images():
    captured: list[list[dict]] = []

    class _Model:
        context_window = 1000
        format_message = staticmethod(lambda **kw: kw)

        def query_text(self, msgs):
            captured.append(msgs)
            return {"role": "assistant", "content": "Summary.", "extra": {"cost": 0.1}}

    class _Agent:
        model, logger, n_calls, cost = _Model(), MagicMock(), 1, 0.0
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "t"},
            {"role": "assistant", "content": "a", "extra": {"response": {"usage": {"total_tokens": 950}}}},
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [{"type": "input_image", "image_url": "data:image/png;base64,AAA"}],
            },
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}}]},
        ]
        _render_template = staticmethod(lambda tpl, **kw: kw.get("summary", tpl))

        def add_messages(self, *ms):
            self.messages.extend(ms)
            return list(ms)

    CompactContext(threshold=0.9)(_Agent())
    sent = json.dumps(captured[0])
    assert "data:image/png;base64" not in sent and "[image]" in sent
