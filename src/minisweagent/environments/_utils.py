import re

_SUBMIT_RE = re.compile(r"""\s*echo[ \t]+(['"]?)COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\1[ \t]*($|&&|;|\n)""")


def is_submission_command(command: object) -> bool:
    """Whether `command` starts with an explicit `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."""
    return isinstance(command, str) and bool(_SUBMIT_RE.match(command))
