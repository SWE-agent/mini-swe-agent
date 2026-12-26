from dataclasses import dataclass
from functools import cached_property

from prompt_toolkit.formatted_text.html import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.shortcuts import PromptSession

from minisweagent import global_config_dir

_history = FileHistory(global_config_dir / "interactive_history.txt")


@dataclass
class _LazyPromptSession:
    """Only probe the terminal when a prompt is actually needed."""

    multiline: bool = False

    @cached_property
    def _session(self) -> PromptSession:
        return PromptSession(history=_history, multiline=self.multiline)

    def prompt(self, *args, **kwargs) -> str:
        return self._session.prompt(*args, **kwargs)


prompt_session = _LazyPromptSession()
_multiline_prompt_session = _LazyPromptSession(multiline=True)


def _multiline_prompt() -> str:
    return _multiline_prompt_session.prompt(
        "",
        bottom_toolbar=HTML(
            "Submit message: <b fg='yellow' bg='black'>Esc, then Enter</b> | "
            "Navigate history: <b fg='yellow' bg='black'>Arrow Up/Down</b> | "
            "Search history: <b fg='yellow' bg='black'>Ctrl+R</b>"
        ),
    )
