class FullContext:
    """Send all messages to the model (no context management)."""

    def __call__(self, agent) -> list[dict]:
        return agent.messages

    def serialize(self) -> dict:
        return {}
