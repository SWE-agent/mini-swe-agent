from pydantic import BaseModel

from minisweagent.context._utils import N_PRESERVED_MESSAGES, estimate_context_tokens, estimate_tokens
from minisweagent.context.truncate import find_truncation_start

DEFAULT_PROMPT_TEMPLATE = """\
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

DEFAULT_SUMMARY_TEMPLATE = """\
[Context compaction] Your earlier work on this task was replaced by the summary below to free up \
context space. The task description above still applies, and the state of the environment (files, \
installed packages, etc.) is unchanged. Continue working on the task from where you left off.

<summary>
{{ summary }}
</summary>\
"""


class CompactContextConfig(BaseModel):
    threshold: float = 0.9
    """Compact once the context reaches this fraction of the model's context window."""
    prompt_template: str = DEFAULT_PROMPT_TEMPLATE
    """Template for the message asking the model to summarize the conversation so far."""
    summary_template: str = DEFAULT_SUMMARY_TEMPLATE
    """Template for the message that replaces the compacted conversation (`summary` holds the model's summary)."""


class CompactContext:
    """Summarize earlier messages when the context gets full, keeping the latest turn if it would overflow.
    Requires the model to implement `context_window` and `query_text(messages) -> dict`.
    """

    def __init__(self, **kwargs):
        self.config = CompactContextConfig(**kwargs)
        self.start = N_PRESERVED_MESSAGES
        """Messages before this index (except system prompt and task) are no longer sent to the model."""
        self.n_compactions = 0

    def __call__(self, agent) -> list[dict]:
        context_window = agent.model.context_window
        messages = agent.messages[:N_PRESERVED_MESSAGES] + agent.messages[self.start :]
        tokens = estimate_context_tokens(messages)
        if tokens is None or tokens < self.config.threshold * context_window:
            return messages
        agent.logger.info(f"Context at ~{tokens}/{context_window} tokens, compacting")
        request = agent.model.format_message(role="user", content=agent._render_template(self.config.prompt_template))
        end = len(agent.messages)
        # If the latest outputs make the summary request too large, reuse the prompt the model already accepted.
        if tokens + estimate_tokens(request) > context_window:
            end = find_truncation_start(agent.messages, self.start, 0) or end
        response = agent.model.query_text(
            [*agent.messages[:N_PRESERVED_MESSAGES], *agent.messages[self.start : end], request]
        )
        agent.n_calls += 1
        agent.cost += response.get("extra", {}).get("cost", 0.0)
        if not (summary := (response.get("content") or "").strip()):
            agent.logger.warning("Model returned an empty summary, skipping compaction")
            return messages
        agent.add_messages(
            agent.model.format_message(
                role="user",
                content=agent._render_template(self.config.summary_template, summary=summary),
                extra={
                    "compaction": {
                        "replaced_messages": [self.start, end],
                        "request": request,
                        "response": response,
                    }
                },
            )
        )
        self.start = end
        self.n_compactions += 1
        return agent.messages[:N_PRESERVED_MESSAGES] + agent.messages[self.start :]

    def serialize(self) -> dict:
        return {"info": {"context": {"start": self.start, "n_compactions": self.n_compactions}}}
