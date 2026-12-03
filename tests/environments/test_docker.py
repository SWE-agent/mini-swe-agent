import os
import subprocess
from unittest.mock import patch

import pytest

from minisweagent.environments.docker import DockerEnvironment, DockerEnvironmentConfig


def is_docker_available():
    """Check if Docker is available and running."""
    try:
        subprocess.run(["docker", "version"], capture_output=True, check=True, timeout=5)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return False


def is_podman_available():
    """Check if Podman is available and running."""
    try:
        subprocess.run(["podman", "version"], capture_output=True, check=True, timeout=5)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return False


# Test parameters for both Docker and Podman
environment_params = [
    pytest.param(
        "docker",
        marks=pytest.mark.skipif(not is_docker_available(), reason="Docker not available"),
        id="docker",
    ),
    pytest.param(
        "podman",
        marks=pytest.mark.skipif(not is_podman_available(), reason="Podman not available"),
        id="podman",
    ),
]


@pytest.mark.parametrize("executable", environment_params)
def test_docker_environment_config_defaults(executable):
    """Test that DockerEnvironmentConfig has correct default values."""
    config = DockerEnvironmentConfig(image="python:3.11", executable=executable)

    assert config.image == "python:3.11"
    assert config.cwd == "/"
    assert config.env == {}
    assert config.forward_env == []
    assert config.timeout == 30
    assert config.executable == executable


@pytest.mark.slow
@pytest.mark.parametrize("executable", environment_params)
def test_docker_environment_basic_execution(executable):
    """Test basic command execution in Docker container."""
    env = DockerEnvironment(image="python:3.11", executable=executable)

    try:
        result = env.execute({"command": "echo 'hello world'"})
        assert result["returncode"] == 0
        assert "hello world" in result["output"]
    finally:
        env.cleanup()


@pytest.mark.slow
@pytest.mark.parametrize("executable", environment_params)
def test_docker_environment_set_env_variables(executable):
    """Test setting environment variables in the container."""
    env = DockerEnvironment(
        image="python:3.11", executable=executable, env={"TEST_VAR": "test_value", "ANOTHER_VAR": "another_value"}
    )

    try:
        # Test single environment variable
        result = env.execute({"command": "echo $TEST_VAR"})
        assert result["returncode"] == 0
        assert "test_value" in result["output"]

        # Test multiple environment variables
        result = env.execute({"command": "echo $TEST_VAR $ANOTHER_VAR"})
        assert result["returncode"] == 0
        assert "test_value another_value" in result["output"]
    finally:
        env.cleanup()


@pytest.mark.slow
@pytest.mark.parametrize("executable", environment_params)
def test_docker_environment_forward_env_variables(executable):
    """Test forwarding environment variables from host to container."""
    with patch.dict(os.environ, {"HOST_VAR": "host_value", "ANOTHER_HOST_VAR": "another_host_value"}):
        env = DockerEnvironment(
            image="python:3.11", executable=executable, forward_env=["HOST_VAR", "ANOTHER_HOST_VAR"]
        )

        try:
            # Test single forwarded environment variable
            result = env.execute({"command": "echo $HOST_VAR"})
            assert result["returncode"] == 0
            assert "host_value" in result["output"]

            # Test multiple forwarded environment variables
            result = env.execute({"command": "echo $HOST_VAR $ANOTHER_HOST_VAR"})
            assert result["returncode"] == 0
            assert "host_value another_host_value" in result["output"]
        finally:
            env.cleanup()


@pytest.mark.slow
@pytest.mark.parametrize("executable", environment_params)
def test_docker_environment_forward_nonexistent_env_variables(executable):
    """Test forwarding non-existent environment variables (should be empty)."""
    env = DockerEnvironment(image="python:3.11", executable=executable, forward_env=["NONEXISTENT_VAR"])

    try:
        result = env.execute({"command": 'echo "[$NONEXISTENT_VAR]"'})
        assert result["returncode"] == 0
        assert "[]" in result["output"]  # Empty variable should result in empty string
    finally:
        env.cleanup()


@pytest.mark.slow
@pytest.mark.parametrize("executable", environment_params)
def test_docker_environment_combined_env_and_forward(executable):
    """Test both setting and forwarding environment variables together."""
    with patch.dict(os.environ, {"HOST_VAR": "from_host"}):
        env = DockerEnvironment(
            image="python:3.11", executable=executable, env={"SET_VAR": "from_config"}, forward_env=["HOST_VAR"]
        )

        try:
            result = env.execute({"command": "echo $SET_VAR $HOST_VAR"})
            assert result["returncode"] == 0
            assert "from_config from_host" in result["output"]
        finally:
            env.cleanup()


@pytest.mark.slow
@pytest.mark.parametrize("executable", environment_params)
def test_docker_environment_env_override_forward(executable):
    """Test that explicitly set env variables take precedence over forwarded ones."""
    with patch.dict(os.environ, {"CONFLICT_VAR": "from_host"}):
        env = DockerEnvironment(
            image="python:3.11",
            executable=executable,
            env={"CONFLICT_VAR": "from_config"},
            forward_env=["CONFLICT_VAR"],
        )

        try:
            result = env.execute({"command": "echo $CONFLICT_VAR"})
            assert result["returncode"] == 0
            # The explicitly set env should take precedence (comes first in docker exec command)
            assert "from_config" in result["output"]
        finally:
            env.cleanup()


@pytest.mark.slow
@pytest.mark.parametrize("executable", environment_params)
def test_docker_environment_custom_cwd(executable):
    """Test executing commands in a custom working directory."""
    env = DockerEnvironment(image="python:3.11", executable=executable, cwd="/tmp")

    try:
        result = env.execute({"command": "pwd"})
        assert result["returncode"] == 0
        assert "/tmp" in result["output"]
    finally:
        env.cleanup()


@pytest.mark.slow
@pytest.mark.parametrize("executable", environment_params)
def test_docker_environment_cwd_parameter_override(executable):
    """Test that the cwd parameter in execute() overrides the config cwd."""
    env = DockerEnvironment(image="python:3.11", executable=executable, cwd="/")

    try:
        result = env.execute({"command": "pwd"}, cwd="/tmp")
        assert result["returncode"] == 0
        assert "/tmp" in result["output"]
    finally:
        env.cleanup()


@pytest.mark.slow
@pytest.mark.parametrize("executable", environment_params)
def test_docker_environment_command_failure(executable):
    """Test that command failures are properly captured."""
    env = DockerEnvironment(image="python:3.11", executable=executable)

    try:
        result = env.execute({"command": "exit 42"})
        assert result["returncode"] == 42
    finally:
        env.cleanup()


@pytest.mark.slow
@pytest.mark.parametrize("executable", environment_params)
def test_docker_environment_custom_container_timeout(executable):
    """Test that custom container_timeout is respected."""
    import time

    env = DockerEnvironment(image="python:3.11", executable=executable, container_timeout="3s")

    try:
        result = env.execute({"command": "echo 'container is running'"})
        assert result["returncode"] == 0
        assert "container is running" in result["output"]
        time.sleep(5)
        with pytest.raises((subprocess.CalledProcessError, subprocess.TimeoutExpired)):
            # This command should fail because the container has stopped
            subprocess.run(
                [executable, "exec", env.container_id, "echo", "still running"],
                check=True,
                capture_output=True,
                timeout=2,
            )
    finally:
        env.cleanup()


def test_docker_environment_timeout_kills_container_process_group():
    """On TimeoutExpired, execute() kills the timed-out in-container process group."""
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) == 1:
            return subprocess.CompletedProcess(cmd, 0, stdout="cid-123\n", stderr="")
        if len(calls) == 2:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=1, output=b"partial output\n")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with patch("minisweagent.environments.docker.subprocess.run", side_effect=fake_run):
        env = DockerEnvironment(image="python:3.11", timeout=1)
        try:
            result = env.execute({"command": "sleep 60 && touch /tmp/late"})
        finally:
            env.container_id = None

    assert result["returncode"] == -1
    assert result["output"] == "partial output\n"
    assert result["extra"]["exception_type"] == "TimeoutExpired"
    assert len(calls) == 3

    exec_cmd = calls[1]
    assert exec_cmd[:4] == ["docker", "exec", "-w", "/"]
    assert "cid-123" in exec_cmd
    sh_idx = exec_cmd.index("sh")
    pid_file = exec_cmd[sh_idx + 4]
    assert pid_file.startswith("/tmp/.mswea_")
    assert exec_cmd[sh_idx + 5 :] == ["bash", "-lc", "sleep 60 && touch /tmp/late"]

    kill_cmd = calls[2]
    assert kill_cmd[:5] == ["docker", "exec", "cid-123", "sh", "-c"]
    assert 'kill -9 -"$p"' in kill_cmd[5]
    assert kill_cmd[7] == pid_file


def test_docker_environment_execute_wraps_custom_interpreter_and_cleans_pidfile():
    """Normal execution wraps configured interpreter cleanly and removes pidfile on exit."""
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) == 1:
            return subprocess.CompletedProcess(cmd, 0, stdout="cid-789\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    with patch("minisweagent.environments.docker.subprocess.run", side_effect=fake_run):
        env = DockerEnvironment(image="python:3.11", interpreter=["python", "-c"], env={"FOO": "bar"})
        try:
            result = env.execute({"command": "print('ok')"}, cwd="/work")
        finally:
            env.container_id = None

    assert result == {"output": "ok\n", "returncode": 0, "exception_info": ""}
    exec_cmd = calls[1]
    assert exec_cmd[:6] == ["docker", "exec", "-w", "/work", "-e", "FOO=bar"]
    sh_idx = exec_cmd.index("sh")
    assert 'rm -f "$f"' in exec_cmd[sh_idx + 2]
    assert exec_cmd[sh_idx + 5 :] == ["python", "-c", "print('ok')"]


def test_docker_environment_timeout_ignores_kill_cleanup_failure():
    """Cleanup errors while killing a timed-out container process must not mask TimeoutExpired."""
    calls = 0

    def fake_run(cmd, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return subprocess.CompletedProcess(cmd, 0, stdout="cid-456\n", stderr="")
        if calls == 2:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=2, output="partial")
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=10)

    with patch("minisweagent.environments.docker.subprocess.run", side_effect=fake_run):
        env = DockerEnvironment(image="python:3.11", timeout=2)
        try:
            result = env.execute({"command": "sleep 60"})
        finally:
            env.container_id = None

    assert result["returncode"] == -1
    assert result["output"] == "partial"
    assert result["extra"]["exception_type"] == "TimeoutExpired"
    assert calls == 3


@pytest.mark.slow
@pytest.mark.parametrize("executable", environment_params)
def test_docker_environment_timeout_kills_in_container_process(executable):
    """Verify timed-out commands do not leave orphan processes running inside the container."""
    env = DockerEnvironment(image="python:3.11", executable=executable, timeout=1)

    try:
        result = env.execute({"command": "sleep 60 && touch /tmp/mswea_late_marker"})
        assert result["returncode"] == -1
        assert result["extra"]["exception_type"] == "TimeoutExpired"

        check = env.execute({"command": "ps -eo args | grep '[s]leep 60' || true; test ! -e /tmp/mswea_late_marker"})
        assert check["returncode"] == 0
        assert "sleep 60" not in check["output"]
    finally:
        env.cleanup()
