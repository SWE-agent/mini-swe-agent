import json
import re

N_PRESERVED_MESSAGES = 2
"""Number of leading messages (system prompt + task) that are never truncated or compacted."""

CHARS_PER_TOKEN = 4
"""Rough characters-per-token ratio used to estimate message sizes."""

TOKENS_PER_IMAGE = 1500
"""Rough token cost of an image, used instead of the length of its base64 data."""


def is_assistant_message(message: dict) -> bool:
    """Whether `message` is a model response (chat completions or responses API format)."""
    return message.get("role") == "assistant" or message.get("object") == "response"


def get_total_tokens(message: dict) -> int | None:
    """Total tokens (prompt + completion) of the model call that produced `message`, if reported."""
    response = message if message.get("object") == "response" else message.get("extra", {}).get("response")
    return (response.get("usage") or {}).get("total_tokens") if isinstance(response, dict) else None


def estimate_tokens(message: dict) -> int:
    """Rough token estimate of a message as it is sent to the API."""
    payload = message.get("output", []) if message.get("object") == "response" else message
    if isinstance(payload, dict):
        payload = {k: v for k, v in payload.items() if k != "extra"}
    text, n_images = re.subn(r'(?<!\\)"data:image/[^"]*"', '""', json.dumps(payload, default=str))
    return len(text) // CHARS_PER_TOKEN + n_images * TOKENS_PER_IMAGE


def estimate_context_tokens(messages: list[dict]) -> int | None:
    """Tokens that `messages` will take up: reported usage of the last model response + estimate for later messages."""
    for i in reversed(range(len(messages))):
        if is_assistant_message(messages[i]):
            tokens = get_total_tokens(messages[i])
            return None if tokens is None else tokens + sum(estimate_tokens(m) for m in messages[i + 1 :])
    return None
