from pydantic import BaseModel

from minisweagent.context._utils import (
    N_PRESERVED_MESSAGES,
    estimate_context_tokens,
    estimate_tokens,
    is_assistant_message,
)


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


class TruncateContextConfig(BaseModel):
    threshold: float = 0.9
    """Truncate once the context reaches this fraction of the model's context window."""
    keep_ratio: float = 0.5
    """When truncating, keep the most recent turns that fit within this fraction of the model's context window."""


class TruncateContext:
    """Drop the oldest turns (keeping system prompt and task) once the context gets close to the context window."""

    def __init__(self, **kwargs):
        self.config = TruncateContextConfig(**kwargs)
        self.start = N_PRESERVED_MESSAGES
        """Messages before this index (except system prompt and task) are no longer sent to the model."""
        self.n_truncations = 0
        self._truncated_at = 0

    def __call__(self, agent) -> list[dict]:
        context_window = agent.model.context_window
        messages = agent.messages[:N_PRESERVED_MESSAGES] + agent.messages[self.start :]
        tokens = estimate_context_tokens(agent.messages[max(self.start, self._truncated_at) :])
        if tokens is None and self._truncated_at > self.start:
            tokens = sum(estimate_tokens(m) for m in messages)
        if tokens is None or tokens < self.config.threshold * context_window:
            return messages
        start = find_truncation_start(agent.messages, self.start, int(self.config.keep_ratio * context_window))
        if start is None:
            return messages
        agent.logger.info(f"Context at ~{tokens}/{context_window} tokens, truncating")
        self.start = start
        self.n_truncations += 1
        self._truncated_at = len(agent.messages)
        return agent.messages[:N_PRESERVED_MESSAGES] + agent.messages[self.start :]

    def serialize(self) -> dict:
        return {"info": {"context": {"start": self.start, "n_truncations": self.n_truncations}}}
