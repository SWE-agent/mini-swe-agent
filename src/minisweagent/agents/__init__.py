"""Agent implementations for mini-SWE-agent."""

import copy

from minisweagent import Agent, Environment, Model
from minisweagent.utils.importing import resolve_class

_AGENT_MAPPING = {
    "default": "minisweagent.agents.default.DefaultAgent",
    "interactive": "minisweagent.agents.interactive.InteractiveAgent",
}


def get_agent_class(spec: str) -> type[Agent]:
    return resolve_class(spec, _AGENT_MAPPING, "agent type")


def get_agent(model: Model, env: Environment, config: dict, *, default_type: str = "") -> Agent:
    config = copy.deepcopy(config)
    agent_class = get_agent_class(config.pop("agent_class", default_type))
    return agent_class(model, env, **config)
