"""Context management strategies for mini-SWE-agent: they select the messages that are sent to the model."""

import copy
import importlib

from minisweagent import ContextManager

_CONTEXT_MAPPING = {
    "full": "minisweagent.context.full.FullContext",
    "truncate": "minisweagent.context.truncate.TruncateContext",
    "compact": "minisweagent.context.compact.CompactContext",
}


def get_context_class(spec: str) -> type[ContextManager]:
    full_path = _CONTEXT_MAPPING.get(spec, spec)
    try:
        module_name, class_name = full_path.rsplit(".", 1)
        module = importlib.import_module(module_name)
        return getattr(module, class_name)
    except (ValueError, ImportError, AttributeError):
        msg = f"Unknown context type: {spec} (resolved to {full_path}, available: {_CONTEXT_MAPPING})"
        raise ValueError(msg)


def get_context_manager(config: dict) -> ContextManager:
    config = copy.deepcopy(config)
    return get_context_class(config.pop("context_class", "compact"))(**config)
