import logging
from contextlib import contextmanager

import pytest
from amber_sdk.models import ExecResult, SandboxInfo

from minisweagent.environments import get_environment
from minisweagent.environments.extra import amber as amber_module
from minisweagent.environments.extra.amber import AmberEnvironment
from minisweagent.exceptions import Submitted


class FakeSandbox:
    def __init__(self, world, fields):
        self.world, self.fields, self.id = world, fields, f"box_{len(world.sandboxes):016d}"
        self.deleted, self.lease = 0, None

    def exec(self, cmd, **kwargs):
        self.world.execs.append({"cmd": cmd, **kwargs})
        if isinstance(self.world.next_result, Exception):
            raise self.world.next_result
        return self.world.next_result

    @contextmanager
    def lease_heartbeat(self, ttl_seconds):
        if self.world.heartbeat_error:
            raise self.world.heartbeat_error
        self.lease = ("held", ttl_seconds)
        yield
        self.lease = ("released", ttl_seconds)

    def delete(self):
        self.deleted += 1
        if self.world.delete_error:
            raise self.world.delete_error


class FakeWorld:
    def __init__(self):
        self.clients, self.sandboxes, self.execs = [], [], []
        self.next_result = ExecResult(exit_code=0, stdout=b"ok\n")
        self.heartbeat_error = self.delete_error = self.create_error = None
        self.place_before_error = False
        self.made = []

    def client(self, api_key, site_url=None):
        world = self

        class Client:
            closed = 0

            def create(self, size, **fields):
                if world.create_error and not world.place_before_error:
                    raise world.create_error
                world.sandboxes.append(FakeSandbox(world, {"size": size, **fields}))
                if world.create_error:
                    raise world.create_error
                return world.sandboxes[-1]

            def list(self, labels=None):
                return [
                    SandboxInfo(id=s.id, state="deleted" if s.deleted else "running")
                    for s in world.sandboxes
                    if all(s.fields["labels"].get(k) == v for k, v in (labels or {}).items())
                ]

            def delete(self, box_id):
                next(s for s in world.sandboxes if s.id == box_id).delete()

            def close(self):
                self.closed += 1

        self.clients.append((api_key, site_url))
        self.made.append(Client())
        return self.made[-1]


@pytest.fixture
def world(monkeypatch):
    w = FakeWorld()
    monkeypatch.setattr(amber_module, "AmberClient", w.client)
    yield w
    w.delete_error = None
    amber_module._cleanup_all()


def test_registered_and_creates_a_leased_sandbox_from_config(world):
    env = get_environment(
        {"environment_class": "amber", "size": "m", "template": "box-m", "network": None, "ttl_seconds": 120}
    )
    assert isinstance(env, AmberEnvironment)
    assert world.sandboxes[0].fields == {
        "size": "m",
        "template": "box-m",
        "network": None,
        "labels": {"created_by": "mini-swe-agent", "create_id": world.sandboxes[0].fields["labels"]["create_id"]},
        "ttl_seconds": 120,
    }
    assert len(world.sandboxes[0].fields["labels"]["create_id"]) == 16
    assert world.sandboxes[0].lease == ("held", 120)
    AmberEnvironment()
    AmberEnvironment(api_key="key-two", site_url="https://amber.test")
    assert world.clients == [(None, None), (None, None), ("key-two", "https://amber.test")]
    assert world.sandboxes[1].fields["size"] == "mu" and world.sandboxes[1].fields["network"] == "public"


def test_execute_runs_the_interpreter_in_cwd_with_env_and_merged_output(world, monkeypatch):
    monkeypatch.setenv("HOST_TOKEN", "from-host")
    monkeypatch.setenv("SHARED", "from-host")
    env = AmberEnvironment(
        cwd="/work", env={"SHARED": "from-config"}, forward_env=["HOST_TOKEN", "SHARED", "UNSET_VAR"], user="owner"
    )
    world.next_result = ExecResult(exit_code=0, stdout=b"one\n", stderr=b"two\n")
    assert env.execute({"command": "make test"}) == {"output": "one\ntwo\n", "returncode": 0, "exception_info": ""}
    assert world.execs[-1] == {
        "cmd": ["sh", "-c", 'exec "$@" 2>&1', "sh", "bash", "-lc", "make test"],
        "cwd": "/work",
        "env": {"HOST_TOKEN": "from-host", "SHARED": "from-config"},
        "user": "owner",
        "timeout": 30,
    }
    env.execute({"command": "pwd"}, cwd="/", timeout=90)
    assert world.execs[-1]["cwd"] == "/" and world.execs[-1]["timeout"] == 90
    AmberEnvironment().execute({"command": "true"})
    assert world.execs[-1]["env"] is None and world.execs[-1]["user"] is None and world.execs[-1]["cwd"] == "/"


@pytest.mark.parametrize(
    ("result", "returncode"),
    [
        (ExecResult(exit_code=2, stdout=b"no such file\n"), 2),
        (ExecResult(exit_code=None, signal=15), 143),
        (ExecResult(exit_code=None), 125),
    ],
)
def test_exit_codes_are_reported_as_a_shell_does(world, result, returncode):
    world.next_result = result
    assert AmberEnvironment().execute({"command": "x"})["returncode"] == returncode


def test_timeout_is_a_timeout_expired_result_with_partial_output(world):
    world.next_result = ExecResult(exit_code=None, stdout=b"started\n", timed_out=True)
    result = AmberEnvironment(timeout=5).execute({"command": "sleep 60"})
    assert result["returncode"] == -1
    assert result["output"] == "started\n"
    assert result["exception_info"] == (
        "An error occurred while executing the command: Command 'sleep 60' timed out after 5 seconds"
    )
    assert result["extra"]["exception_type"] == "TimeoutExpired"


def test_sdk_errors_become_results(world):
    world.next_result = ConnectionError("connection reset")
    assert AmberEnvironment().execute({"command": "true"}) == {
        "output": "",
        "returncode": -1,
        "exception_info": "An error occurred while executing the command: connection reset",
        "extra": {"exception_type": "ConnectionError", "exception": "connection reset"},
    }


def test_submission_raises_submitted(world):
    world.next_result = ExecResult(exit_code=0, stdout=b"COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\ndiff --git a b\n")
    with pytest.raises(Submitted) as raised:
        AmberEnvironment().execute({"command": "git diff"})
    assert raised.value.messages[0]["extra"]["submission"] == "diff --git a b\n"


def test_cleanup_releases_the_lease_and_deletes_the_sandbox_once(world):
    with AmberEnvironment(ttl_seconds=300) as env:
        sandbox = env.sandbox
    assert sandbox.lease == ("released", 300) and sandbox.deleted == 1
    env.cleanup()
    assert sandbox.deleted == 1 and [c.closed for c in world.made] == [1]
    with pytest.raises(AssertionError, match="already cleaned up"):
        env.execute({"command": "true"})


def test_a_failed_delete_is_logged_and_left_to_the_lease(world, caplog):
    env = AmberEnvironment(ttl_seconds=300)
    world.delete_error = ConnectionError("site unreachable")
    with caplog.at_level(logging.WARNING, logger="minisweagent.environment"):
        env.cleanup()
    assert env.sandbox is None and world.sandboxes[0].deleted == 1 and world.made[0].closed == 1
    assert "site unreachable" in caplog.text and "within 300 seconds" in caplog.text


def test_a_failed_lease_deletes_the_new_sandbox(world):
    world.heartbeat_error = RuntimeError("lease refused")
    with pytest.raises(RuntimeError, match="lease refused"):
        AmberEnvironment()
    assert world.sandboxes[0].deleted == 1 and world.made[0].closed == 1


def test_a_failed_create_closes_the_client(world):
    world.create_error = ConnectionError("site unreachable")
    with pytest.raises(ConnectionError, match="site unreachable"):
        AmberEnvironment()
    assert world.sandboxes == [] and world.made[0].closed == 1


def test_a_create_that_fails_after_placement_leaves_no_sandbox(world):
    world.create_error = ConnectionResetError("dropped after placement")
    world.place_before_error = True
    with pytest.raises(ConnectionResetError):
        AmberEnvironment()
    assert world.sandboxes[0].deleted == 1 and world.made[0].closed == 1


def test_each_environment_reads_the_key_and_site_when_it_starts(monkeypatch, tmp_path):
    """A changed AMBER_API_KEY or AMBER_SITE_URL reaches the next environment. No client is cached."""
    from amber_sdk import AmberClient as RealClient

    world, made = FakeWorld(), []

    class RecordingClient(RealClient):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.closed = False
            made.append(self)

        def create(self, size, **fields):
            world.sandboxes.append(FakeSandbox(world, {"size": size, **fields}))
            return world.sandboxes[-1]

        def close(self):
            self.closed = True
            super().close()

    def started_with(client):
        return client._config.api_key.reveal(), client._config.site_host

    monkeypatch.setattr(amber_module, "AmberClient", RecordingClient)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AMBER_API_KEY", "amk_test_first")
    monkeypatch.setenv("AMBER_SITE_URL", "https://first.invalid")
    first = AmberEnvironment()
    monkeypatch.setenv("AMBER_API_KEY", "amk_test_second")
    monkeypatch.setenv("AMBER_SITE_URL", "https://second.invalid")
    second = AmberEnvironment()
    assert started_with(made[0]) == ("amk_test_first", "first.invalid")
    assert started_with(made[1]) == ("amk_test_second", "second.invalid")
    first.cleanup()
    assert made[0].closed and not made[1].closed
    second.cleanup()
    assert made[1].closed and [s.deleted for s in world.sandboxes] == [1, 1]


def test_open_sandboxes_are_deleted_at_exit(world):
    envs = [AmberEnvironment(), AmberEnvironment()]
    envs[0].cleanup()
    amber_module._cleanup_all()
    assert [s.deleted for s in world.sandboxes] == [1, 1]


def test_the_api_key_is_never_serialized(world):
    env = AmberEnvironment(api_key="secret-key")
    assert world.clients == [("secret-key", None)]
    assert "api_key" not in env.serialize()["info"]["config"]["environment"]
    assert "secret-key" not in str(env.serialize())
    assert "secret-key" not in str(env.get_template_vars())
    assert "secret-key" not in repr(env.config)
