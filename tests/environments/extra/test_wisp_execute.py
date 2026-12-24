"""Tests for how WispEnvironment handles results. They use a fake session, so they need neither wisp nor Linux."""

from types import SimpleNamespace

import pytest

from minisweagent.exceptions import Submitted

pytest.importorskip("wisp_sandbox")

from minisweagent.environments.extra import wisp as wisp_module
from minisweagent.environments.extra.wisp import MAX_OUTPUT_BYTES, WispEnvironment


@pytest.fixture
def run(monkeypatch):
    """Execute a command for which the session returns the given result or raises the given exception."""

    def _run(error: Exception | None = None, **result) -> dict:
        ok = {"status": "exited", "exit_code": 0, "stdout": "", "stderr": "", "error": None}
        results = iter([ok, ok | result])  # the first command prepares the sandbox

        def fake_exec(*args, **kwargs):
            fields = next(results)
            if error is not None and fields is not ok:
                raise error
            return SimpleNamespace(**fields)

        session = SimpleNamespace(exec=fake_exec, kill=lambda: None)
        client = SimpleNamespace(session=lambda **kwargs: session)
        monkeypatch.setattr(wisp_module.wisp, "Wisp", lambda *args, **kwargs: client)
        monkeypatch.setattr(WispEnvironment, "_get_image", lambda self: None)
        return WispEnvironment(image="unused").execute({"command": "unused"})

    return _run


def test_wisp_messages_are_shown(run):
    """Wisp's reason for not starting a command is part of the output."""
    message = "wisp: enter workdir /gone: No such file or directory\n"
    assert run(exit_code=125, stderr=message) == {"output": message, "returncode": 125, "exception_info": ""}


def test_wisp_invalid_command_is_reported(run):
    """Commands that can't be sent are reported to the agent instead of ending the run."""
    output = run(error=ValueError("cmd arguments must be strings without NUL bytes"))
    assert output["returncode"] == -1
    assert output["extra"]["exception_type"] == "ValueError"
    assert "NUL bytes" in output["exception_info"]


def test_wisp_closed_session_is_raised(run):
    with pytest.raises(wisp_module.wisp.SessionClosedError):
        run(error=wisp_module.wisp.SessionClosedError("the session has ended"))


def test_wisp_truncated_submission_is_not_accepted(run):
    marker = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n"
    with pytest.raises(Submitted):
        run(stdout=marker + "patch\n")
    output = run(stdout=marker.ljust(MAX_OUTPUT_BYTES, "x"))
    assert "rest was dropped" in output["exception_info"]
    assert output["returncode"] == 0


def test_wisp_truncated_output_keeps_timeout(run):
    output = run(status="timeout", exit_code=124, stdout="x" * MAX_OUTPUT_BYTES)
    assert output["returncode"] == -1
    assert "timed out after 30 seconds" in output["exception_info"]
    assert "rest was dropped" in output["exception_info"]
