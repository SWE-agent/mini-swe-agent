from pathlib import Path

import pytest

from minisweagent.config import get_config_from_spec
from minisweagent.environments import get_environment
from minisweagent.environments.extra.checked_local import CheckedLocalEnvironment
from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge

SUBMIT = {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && echo original"}


def test_check_then_repair(tmp_path: Path):
    env = CheckedLocalEnvironment(
        env={"EXPECTED": "fixed"},
        submission_check='echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT; grep -qx "$EXPECTED" result',
    )
    assert env.execute({"command": "echo broken > result"}, cwd=str(tmp_path))["returncode"] == 0
    failed = env.execute(SUBMIT, cwd=str(tmp_path))
    assert failed["returncode"] == 1
    assert "Submission blocked" in failed["output"]
    env.execute({"command": "echo fixed > result"}, cwd=str(tmp_path))
    with pytest.raises(Submitted) as exc:
        env.execute(SUBMIT, cwd=str(tmp_path))
    assert exc.value.messages[0]["extra"]["submission"] == "original\n"


def test_missing_check_in_preset(tmp_path: Path):
    config = recursive_merge(get_config_from_spec("mini"), get_config_from_spec("throng"))
    config["environment"]["env"]["PATH"] = str(tmp_path)
    assert config["agent"]["step_limit"] > 0
    result = get_environment(config["environment"]).execute(SUBMIT, cwd=str(tmp_path))
    assert result["returncode"] != 0
    assert "Submission blocked by throng check" in result["output"]


def test_timeout_blocks_submission():
    result = CheckedLocalEnvironment(submission_check="sleep 10", check_timeout=1).execute(SUBMIT)
    assert result["returncode"] == -1
    assert result["extra"]["exception_type"] == "TimeoutExpired"
