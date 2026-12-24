import os
import shutil

import pytest

from minisweagent.exceptions import Submitted

pytest.importorskip("wisp_sandbox")

from minisweagent.environments.extra.wisp import WispEnvironment

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not (os.getenv("MSWEA_WISP_EXECUTABLE") or os.getenv("WISP_BIN") or shutil.which("wisp"))
        or not shutil.which(os.getenv("MSWEA_SKOPEO_EXECUTABLE", "skopeo")),
        reason="wisp or skopeo not available",
    ),
]


@pytest.fixture
def make_env():
    envs = []

    def _make_env(**kwargs) -> WispEnvironment:
        envs.append(
            WispEnvironment(
                **{"image": "docker://docker.io/library/python:3.11-slim", "memory": "512MiB", "disk": "128MiB"}
                | kwargs
            )
        )
        return envs[-1]

    yield _make_env
    for env in envs:
        env.cleanup()


def test_wisp_execute(make_env, monkeypatch):
    """Output order, exit codes, working directory and environment variables."""
    monkeypatch.setenv("FORWARDED", "from_host")
    monkeypatch.setenv("OVERRIDDEN", "from_host")
    monkeypatch.setenv("NOT_FORWARDED", "from_host")
    env = make_env(cwd="/tmp", env={"OVERRIDDEN": "from_config"}, forward_env=["FORWARDED", "OVERRIDDEN", "UNSET"])
    assert env.execute({"command": "echo a; echo b >&2; echo c; exit 42"}) == {
        "output": "a\nb\nc\n",
        "returncode": 42,
        "exception_info": "",
    }
    command = {"command": "echo $PWD $FORWARDED $OVERRIDDEN ${NOT_FORWARDED:-unset}"}
    assert env.execute(command)["output"] == "/tmp from_host from_config unset\n"
    assert env.execute(command, cwd="/usr")["output"].startswith("/usr ")


def test_wisp_timeout_keeps_sandbox(make_env):
    """A timeout returns the partial output, and files from earlier commands survive it."""
    env = make_env()
    env.execute({"command": "echo kept > /file"})
    result = env.execute({"command": "echo partial; sleep 30"}, timeout=1)
    assert (result["output"], result["returncode"]) == ("partial\n", -1)
    assert "timed out after 1 seconds" in result["exception_info"]
    assert result["extra"]["exception_type"] == "TimeoutExpired"
    assert env.execute({"command": "cat /file"})["output"] == "kept\n"


def test_wisp_environments_are_isolated(make_env):
    """Environments with the same image share neither changes with each other nor with later ones."""
    first, second = make_env(), make_env()
    first.execute({"command": "echo first > /file; rm /etc/debian_version"})
    second.execute({"command": "echo second > /file"})
    assert first.execute({"command": "cat /file"})["output"] == "first\n"
    assert second.execute({"command": "cat /file"})["output"] == "second\n"
    first.cleanup()
    assert make_env().execute({"command": "test ! -e /file && test -e /etc/debian_version"})["returncode"] == 0


def test_wisp_network(make_env):
    """Localhost works, everything else is unreachable."""
    connect = "python3 -c 'import socket; socket.create_connection((\"{}\", {}), 5)'"
    env = make_env()
    server = "python3 -m http.server 8000 >/dev/null 2>&1 & sleep 2; "
    assert env.execute({"command": server + connect.format("localhost", 8000)})["returncode"] == 0
    assert env.execute({"command": connect.format("1.1.1.1", 443)})["returncode"] == 1


def test_wisp_out_of_memory(make_env):
    """Running out of memory is reported and ends the sandbox."""
    env = make_env(memory="256MiB", disk="64MiB")
    result = env.execute({"command": "python3 -c 'bytearray(10**9)'"})
    assert result["returncode"] == -1
    assert result["extra"]["exception_type"] == "oom"
    with pytest.raises(Exception, match="session has ended"):
        env.execute({"command": "true"})


def test_wisp_submission(make_env):
    env = make_env()
    with pytest.raises(Submitted) as e:
        env.execute({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && echo patch"})
    assert e.value.messages[0]["extra"] == {"exit_status": "Submitted", "submission": "patch\n"}


def test_wisp_unknown_image(tmp_path):
    """A failed download names the image and leaves nothing in the cache."""
    with pytest.raises(RuntimeError, match="Error downloading image oci:/does-not-exist"):
        WispEnvironment(image="oci:/does-not-exist", cache_dir=tmp_path)
    assert [path.suffix for path in tmp_path.iterdir()] == [".lock"]
