import json
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("openrouter_response_model", "OpenRouterResponseModel"),
        ("litellm_response_model", "LitellmResponseModel"),
        ("portkey_response_model", "PortkeyResponseAPIModel"),
    ],
)
def test_initial_response_messages_expand_images(module: str, name: str):
    script = """
import importlib, json, sys
from minisweagent.models.utils.openai_multimodal import DEFAULT_MULTIMODAL_REGEX
cls = getattr(importlib.import_module(sys.argv[1]), sys.argv[2])
model = cls(model_name="test-model", multimodal_regex=DEFAULT_MULTIMODAL_REGEX)
content = "Before<MSWEA_MULTIMODAL_CONTENT><CONTENT_TYPE>image_url</CONTENT_TYPE>https://example.com/image.png</MSWEA_MULTIMODAL_CONTENT>After"
expanded = model.format_message(role="user", content=content, extra={"task": "image"})
model.config.multimodal_regex = ""
disabled = model.format_message(role="user", content=content)
print(json.dumps({"expanded": expanded, "disabled": disabled, "original": content}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, f"minisweagent.models.{module}", name],
        env={**os.environ, "PORTKEY_API_KEY": "test-only-no-request", "MSWEA_SILENT_STARTUP": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    messages = json.loads(result.stdout)
    assert messages["expanded"]["content"] == [
        {"type": "input_text", "text": "Before"},
        {"type": "input_image", "image_url": "https://example.com/image.png"},
        {"type": "input_text", "text": "After"},
    ]
    assert messages["expanded"]["role"] == "user"
    assert messages["expanded"]["extra"] == {"task": "image"}
    assert messages["disabled"]["content"] in (
        messages["original"],
        [{"type": "input_text", "text": messages["original"]}],
    )
