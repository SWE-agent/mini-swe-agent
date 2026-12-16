"""Helpers for keeping the agent's context within the model's context window.

Two strategies are supported (see `AgentConfig.context_strategy`):

- ``truncate``: drop the oldest turns so that the remaining ones fit within a fraction of the context window.
- ``compact``: ask the model to summarize the conversation so far and continue from that summary.

Both strategies only ever drop or replace messages *after* the first two (the system prompt and the
task/instance message), so these are always preserved verbatim.
"""

import json

N_PRESERVED_MESSAGES = 2
"""Number of leading messages (system prompt + task) that are never truncated or compacted."""

CHARS_PER_TOKEN = 4
"""Rough characters-per-token ratio used to estimate message sizes for truncation."""

DEFAULT_COMPACTION_PROMPT_TEMPLATE = """\
Your context window is almost full, so the conversation so far will be replaced by a summary that you write now.
Write a detailed summary that allows you to continue working on the task without repeating any work that \
has already been done. It should be detailed enough to answer specific questions about what you did, \
what you found out, and why.

Organize your summary into these sections:

1. Task: what you were asked to do, including all requirements and constraints.
2. Approach: your overall plan and how you have gone about it so far.
3. Key decisions: important choices you made, alternatives you considered, and why you rejected them.
4. Files: every file you created, modified, or inspected (with full paths) and what changed in each.
5. Code details: relevant functions, classes, variables, and commands, and what they do.
6. Important outputs: command outputs, test results, and other observations you will need later.
7. Errors: problems you ran into and how you resolved them (or that they are still unresolved).
8. Current state and next steps: where you are now, what remains to be done, and what to do next.

Respond with the summary only. Do not call any tools.\
"""

DEFAULT_COMPACTION_SUMMARY_TEMPLATE = """\
[Context compaction] Your earlier work on this task was replaced by the summary below to free up \
context space. The task description above still applies, and the state of the environment (files, \
installed packages, etc.) is unchanged. Continue working on the task from where you left off.

<summary>
{{ summary }}
</summary>\
"""


def is_assistant_message(message: dict) -> bool:
    """Whether `message` is a model response (chat completions or responses API format)."""
    return message.get("role") == "assistant" or message.get("object") == "response"


def get_total_tokens(message: dict) -> int | None:
    """Total tokens (prompt + completion) of the model call that produced `message`, if reported."""
    usage = message.get("usage")  # responses API: the message is the response object itself
    if not isinstance(usage, dict):
        response = message.get("extra", {}).get("response")
        usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict) or usage.get("total_tokens") is None:
        return None
    return int(usage["total_tokens"])


def get_last_total_tokens(messages: list[dict], start: int = 0) -> int | None:
    """Total tokens of the most recent model response at index >= `start`, if reported."""
    for message in reversed(messages[start:]):
        if is_assistant_message(message):
            return get_total_tokens(message)
    return None


def estimate_tokens(message: dict) -> int:
    """Rough token estimate of a message as it is sent to the API."""
    payload = message.get("output", []) if message.get("object") == "response" else message
    if isinstance(payload, dict):
        payload = {k: v for k, v in payload.items() if k != "extra"}
    return len(json.dumps(payload, default=str)) // CHARS_PER_TOKEN


def find_truncation_start(messages: list[dict], start: int, budget_tokens: int) -> int | None:
    """Index from which to keep messages so that the kept messages fit within `budget_tokens`.

    Only considers indices >= `start`. The kept messages always begin with a model response (so that
    tool results are never separated from their tool calls) and always include the latest model
    response, even if it alone exceeds the budget. Returns None if nothing can be dropped.
    """
    start = max(start, N_PRESERVED_MESSAGES)
    candidates = [i for i in range(start, len(messages)) if is_assistant_message(messages[i])]
    if not candidates:
        return None
    cut = candidates[-1]
    kept_tokens = sum(estimate_tokens(m) for m in messages[cut:])
    for prev, current in zip(reversed(candidates[:-1]), reversed(candidates[1:])):
        kept_tokens += sum(estimate_tokens(m) for m in messages[prev:current])
        if kept_tokens > budget_tokens:
            break
        cut = prev
    return cut if cut > start else None
