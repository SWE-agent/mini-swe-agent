import os
import subprocess
import sys

import pytest

from minisweagent.environments.singularity import SingularityEnvironmentConfig


@pytest.mark.parametrize(("retries",), [(0,), (-1,)])  # noqa: PT006
def test_invalid_build_retries_fail_at_configuration(retries: int):
    script = """
import gc, sys
from pydantic import ValidationError
from minisweagent.environments import get_environment
try:
    get_environment({"environment_class": "singularity", "image": "unused:test", "sandbox_build_retries": int(sys.argv[1])})
except ValidationError as error:
    assert error.errors()[0]["loc"] == ("sandbox_build_retries",)
else:
    raise AssertionError("Invalid retries accepted")
gc.collect()
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(retries)],
        env={**os.environ, "MSWEA_SILENT_STARTUP": "1"},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Exception ignored" not in result.stderr


def test_valid_build_retry_configuration_is_preserved():
    assert SingularityEnvironmentConfig(image="test").sandbox_build_retries == 3
    assert SingularityEnvironmentConfig(image="test", sandbox_build_retries=1).sandbox_build_retries == 1
