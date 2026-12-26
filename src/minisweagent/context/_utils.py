import json

N_PRESERVED_MESSAGES = 2
"""Number of leading messages (system prompt + task) that are never truncated or compacted."""

CHARS_PER_TOKEN = 4
"""Rough characters-per-token ratio used to estimate message sizes."""


def is_assistant_message(message: dict) -> bool:
    """Whether `message` is a model response (chat completions or responses API format)."""
    return message.get("role") == "assistant" or message.get("object") == "response"


def get_total_tokens(message: dict) -> int | None:
    """Total tokens (prompt + completion) of the model call that produced `message`, if reported."""
    response = message if message.get("object") == "response" else message.get("extra", {}).get("response")
    usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict):
        return None
    if total := usage.get("total_tokens"):
        return total
    for input_key, output_key in (("prompt_tokens", "completion_tokens"), ("input_tokens", "output_tokens")):
        if isinstance(usage.get(input_key), int) and isinstance(usage.get(output_key), int):
            return usage[input_key] + usage[output_key]
    return total


def estimate_tokens(message: dict) -> int:
    """Rough token estimate of a message as it is sent to the API."""
    payload = message.get("output", []) if message.get("object") == "response" else message
    if isinstance(payload, dict):
        payload = {k: v for k, v in payload.items() if k != "extra"}
    return len(json.dumps(payload, default=str)) // CHARS_PER_TOKEN


def estimate_context_tokens(messages: list[dict]) -> int | None:
    """Tokens that `messages` will take up: reported usage of the last model response + estimate for later messages."""
    for i in reversed(range(len(messages))):
        if is_assistant_message(messages[i]):
            tokens = get_total_tokens(messages[i])
            return None if tokens is None else tokens + sum(estimate_tokens(m) for m in messages[i + 1 :])
    return None
