from pathlib import Path

import pytest
import yaml

from minisweagent.models.test_models import DeterministicToolcallModel, make_toolcall_output

SUBMIT = "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'"


class RecordingToolcallModel(DeterministicToolcallModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.queried: list[list[dict]] = []

    def query(self, messages: list[dict], **kwargs) -> dict:
        self.queried.append(messages)
        return super().query(messages, **kwargs)


def make_model(commands_and_tokens: list[tuple[str, int]], context_window: int | None = 1000) -> RecordingToolcallModel:
    outputs = []
    for i, (command, tokens) in enumerate(commands_and_tokens):
        tool_call = {"id": f"call_{i}", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
        output = make_toolcall_output(None, [tool_call], [{"command": command, "tool_call_id": f"call_{i}"}])
        output["extra"]["response"] = {"usage": {"total_tokens": tokens}}
        outputs.append(output)
    return RecordingToolcallModel(outputs=outputs, context_window=context_window)


@pytest.fixture
def agent_config():
    return yaml.safe_load(Path("src/minisweagent/config/mini.yaml").read_text())["agent"] | {"cost_limit": 0}
