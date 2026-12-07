import pytest

from minisweagent.environments.local import LocalEnvironment


def test_zero_timeout_override_matches_zero_configured_timeout(tmp_path):
    command = {"command": "sleep 0.2; printf completed"}
    configured = LocalEnvironment(cwd=str(tmp_path), timeout=0).execute(command)
    overridden = LocalEnvironment(cwd=str(tmp_path), timeout=10).execute(command, timeout=0)
    assert configured["extra"]["exception_type"] == "TimeoutExpired"
    assert overridden["extra"]["exception_type"] == "TimeoutExpired"
    assert overridden["returncode"] == configured["returncode"] == -1
    assert "completed" not in overridden["output"]


@pytest.mark.parametrize(("timeout", "configured_timeout"), [(None, 2), (2, 0)])
def test_default_and_positive_timeout_overrides_remain_effective(tmp_path, timeout, configured_timeout):
    output = LocalEnvironment(cwd=str(tmp_path), timeout=configured_timeout).execute(
        {"command": "printf completed"}, timeout=timeout
    )
    assert output == {"output": "completed", "returncode": 0, "exception_info": ""}
