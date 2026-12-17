import os
import re
from unittest.mock import MagicMock, patch

import pytest
from blinkvm import CommandExitException, TimeoutException

from minisweagent.environments import get_environment_class
from minisweagent.environments.extra.blinkvm import BlinkVMEnvironment, template_name
from minisweagent.exceptions import Submitted

SWEBENCH_IMAGE = "docker.io/swebench/sweb.eval.x86_64.django_1776_django-11099:latest"


def _make_env(template_exists: bool = True, **kwargs) -> tuple[BlinkVMEnvironment, MagicMock, MagicMock]:
    """Create a BlinkVMEnvironment with the BlinkVM SDK mocked (no API calls)."""
    with (
        patch("minisweagent.environments.extra.blinkvm.Sandbox") as sandbox_cls,
        patch("minisweagent.environments.extra.blinkvm.Template") as template_cls,
    ):
        template_cls.exists.return_value = template_exists
        env = BlinkVMEnvironment(**{"image": "python:3.11", **kwargs})
    return env, sandbox_cls, template_cls


def _result(stdout: str = "", exit_code: int = 0) -> MagicMock:
    return MagicMock(stdout=stdout, exit_code=exit_code)


def test_registered_short_name():
    assert get_environment_class("blinkvm") is BlinkVMEnvironment


@pytest.mark.parametrize(
    ("image", "prefix"),
    [
        ("python:3.11", "python-3-11-"),
        (SWEBENCH_IMAGE, "swebench-sweb-eval-x86-64-django-1776-django-11099-lat"),
        ("ghcr.io/" + "a" * 100 + ":v1", "ghcr-io-" + "a" * 46 + "-"),
    ],
)
def test_template_name(image, prefix):
    name = template_name(image)
    assert name.startswith(prefix)
    assert re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", name)
    assert name == template_name(image)
    assert name != template_name(image + "x")


def test_builds_missing_template_then_starts_sandbox():
    env, sandbox_cls, template_cls = _make_env(
        template_exists=False, image=SWEBENCH_IMAGE, cpu_count=4, memory_mb=8192, sandbox_timeout=600
    )
    name = template_name(SWEBENCH_IMAGE)
    template_cls.return_value.from_image.assert_called_once_with(SWEBENCH_IMAGE)
    template_cls.build.assert_called_once_with(
        template_cls.return_value.from_image.return_value,
        name,
        cpu_count=4,
        memory_mb=8192,
        timeout=1800,
    )
    sandbox_cls.create.assert_called_once_with(name, timeout=600)
    assert env.sandbox is sandbox_cls.create.return_value


def test_reuses_existing_template():
    _, sandbox_cls, template_cls = _make_env(template_exists=True, template="my-template")
    template_cls.exists.assert_called_once_with("my-template")
    template_cls.build.assert_not_called()
    sandbox_cls.create.assert_called_once_with("my-template", timeout=7200)


def test_execute_passes_interpreter_cwd_env_and_timeout():
    env, _, _ = _make_env(cwd="/testbed", timeout=42, env={"A": "1", "B": "env"}, forward_env=["B", "C", "MISSING"])
    env.sandbox.commands.run.return_value = _result("out and err\n")
    with patch.dict(os.environ, {"B": "host", "C": "host"}):
        result = env.execute({"command": "echo hi"})
    assert result == {"output": "out and err\n", "returncode": 0, "exception_info": ""}
    env.sandbox.commands.run.assert_called_once_with(
        ["sh", "-c", 'exec "$@" 2>&1', "sh", "bash", "-lc", "echo hi"],
        user="root",
        cwd="/testbed",
        envs={"A": "1", "B": "env", "C": "host"},
        timeout=42,
    )


def test_execute_overrides_cwd_and_timeout():
    env, _, _ = _make_env(cwd="/testbed", interpreter=["bash", "-c"], user="agent")
    env.sandbox.commands.run.return_value = _result()
    env.execute({"command": "pwd"}, cwd="/tmp", timeout=5)
    env.sandbox.commands.run.assert_called_once_with(
        ["sh", "-c", 'exec "$@" 2>&1', "sh", "bash", "-c", "pwd"], user="agent", cwd="/tmp", envs=None, timeout=5
    )


def test_execute_nonzero_exit_returns_output():
    env, _, _ = _make_env()
    env.sandbox.commands.run.side_effect = CommandExitException("partial\nfailed\n", "", 2)
    assert env.execute({"command": "false"}) == {"output": "partial\nfailed\n", "returncode": 2, "exception_info": ""}


def test_execute_timeout_returns_error():
    env, _, _ = _make_env()
    env.sandbox.commands.run.side_effect = TimeoutException("command timed out after 3 s", 408, "command_timeout")
    result = env.execute({"command": "sleep 10"}, timeout=3)
    assert result["returncode"] == -1
    assert "timed out" in result["exception_info"]
    assert result["extra"]["exception_type"] == "TimeoutException"


def test_execute_raises_submitted():
    env, _, _ = _make_env()
    env.sandbox.commands.run.return_value = _result("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\ndiff --git a/f b/f\n")
    with pytest.raises(Submitted) as exc_info:
        env.execute({"command": "submit"})
    assert exc_info.value.messages[0]["extra"] == {"exit_status": "Submitted", "submission": "diff --git a/f b/f\n"}


def test_execute_no_submit_on_nonzero_returncode():
    env, _, _ = _make_env()
    env.sandbox.commands.run.side_effect = CommandExitException("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", "", 1)
    assert env.execute({"command": "submit"})["returncode"] == 1


def test_serialize_and_template_vars():
    env, _, _ = _make_env(cwd="/testbed")
    serialized = env.serialize()["info"]["config"]
    assert serialized["environment"]["image"] == "python:3.11"
    assert serialized["environment_type"] == "minisweagent.environments.extra.blinkvm.BlinkVMEnvironment"
    assert env.get_template_vars(extra="x")["cwd"] == "/testbed"
    assert env.get_template_vars(extra="x")["extra"] == "x"


def test_cleanup_kills_sandbox_once():
    env, _, _ = _make_env()
    sandbox = env.sandbox
    env.cleanup()
    env.cleanup()
    sandbox.kill.assert_called_once_with()
    assert env.sandbox is None


@pytest.mark.slow
@pytest.mark.skipif(not os.getenv("BLINK_SANDBOX_API_KEY"), reason="BLINK_SANDBOX_API_KEY not set")
def test_live_blinkvm():
    env = BlinkVMEnvironment(image="python:3.12-slim", cwd="/tmp", interpreter=["bash", "-c"], env={"X": "1"})
    try:
        assert env.execute({"command": "echo $X; echo err >&2; pwd; whoami"})["output"] == "1\nerr\n/tmp\nroot\n"
        assert env.execute({"command": "exit 3"})["returncode"] == 3
        assert env.execute({"command": "sleep 10"}, timeout=2)["returncode"] == -1
    finally:
        env.cleanup()
