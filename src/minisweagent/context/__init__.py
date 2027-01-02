"""Context management strategies for mini-SWE-agent: they select the messages that are sent to the model."""

import copy

from minisweagent import ContextManager
from minisweagent.utils.importing import resolve_class

_CONTEXT_MAPPING = {
    "full": "minisweagent.context.full.FullContext",
    "truncate": "minisweagent.context.truncate.TruncateContext",
    "compact": "minisweagent.context.compact.CompactContext",
}


def get_context_class(spec: str) -> type[ContextManager]:
    return resolve_class(spec, _CONTEXT_MAPPING, "context type")


def get_context_manager(config: dict) -> ContextManager:
    config = copy.deepcopy(config)
    return get_context_class(config.pop("context_class", "compact"))(**config)
