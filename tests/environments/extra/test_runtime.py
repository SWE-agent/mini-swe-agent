import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from withruntime import NotFoundError, Runtime

from minisweagent.environments import get_environment
from minisweagent.environments.extra import runtime as runtime_module
from minisweagent.environments.extra.runtime import RuntimeEnvironment
from minisweagent.exceptions import Submitted


def _process(state="exited", exit_code=0):
    return SimpleNamespace(state=state, exit_code=exit_code)


class FakeStream:
    def __init__(self, chunks, process):
        self.chunks, self.process = chunks, process

    def __iter__(self):
        return iter(SimpleNamespace(text=text) for text in self.chunks)

    def wait(self):
        return self.process


class FakeSandbox:
    def __init__(self, world, fields):
        self.world, self.fields, self.id = world, fields, f"sbx_{len(world.sandboxes)}"
        self.deleted = False

    def exec_stream(self, cmd, **options):
        self.world.execs.append({"cmd": cmd, **options})
        return FakeStream(*self.world.next)

    def delete(self):
        self.deleted = True


class FakeImages:
    def __init__(self, world):
        self.world = world

    def get(self, ref):
        if ref not in self.world.images:
            raise NotFoundError(404, "not_found", ref, "req_1", None)
        image = self.world.images[ref]
        if image.state == "making":
            image.state, image.error = ("failed", "no such image") if self.world.fail else ("ready", None)
        return image

    def create(self, **fields):
        self.world.creates.append(fields)
        image = SimpleNamespace(id=f"img_{len(self.world.creates)}", state="making", error=None)
        self.world.images[image.id] = self.world.images[fields["name"]] = image
        return image


class FakeWorld:
    def __init__(self):
        self.sandboxes, self.execs, self.creates, self.images = [], [], [], {}
        self.fail = False
        self.next = (["ok\n"], _process())

    def runtime(self, api_key=None):
        world, self.api_key = self, api_key

        class Sandboxes:
            def create(self, **fields):
                world.sandboxes.append(FakeSandbox(world, fields))
                return world.sandboxes[-1]

        return SimpleNamespace(sandboxes=Sandboxes(), images=FakeImages(world))


@pytest.fixture
def world():
    w = FakeWorld()
    with (
        patch.object(runtime_module, "Runtime", side_effect=w.runtime),
        patch.object(runtime_module, "_POLL_SECONDS", 0),
    ):
        yield w


def test_registered_under_runtime(world):
    assert isinstance(get_environment({"environment_class": "runtime"}), RuntimeEnvironment)


def test_creates_a_sandbox_under_a_renewed_lease_and_deletes_it(world):
    env = RuntimeEnvironment(vcpu=2, memory_gb=4, create={"disk_gb": 16})
    assert world.sandboxes[0].fields == {
        "vcpu": 2,
        "memory_gb": 4,
        "disk_gb": 16,
        "delete_after_seconds": 600,
        "labels": {"created_by": "mini-swe-agent"},
    }
    assert env.lease is not None
    env.cleanup()
    assert world.sandboxes[0].deleted and env.lease._done.is_set()


def test_a_lifetime_the_caller_sets_is_not_renewed(world):
    env = RuntimeEnvironment(create={"delete_after_seconds": 3600})
    assert world.sandboxes[0].fields["delete_after_seconds"] == 3600 and env.lease is None


def test_runs_in_cwd_with_env_as_the_asked_user(world, monkeypatch):
    monkeypatch.setenv("HOST_TOKEN", "t")
    env = RuntimeEnvironment(cwd="/testbed", env={"PAGER": "cat"}, forward_env=["HOST_TOKEN", "UNSET_VAR"])
    world.next = (["out\n", "err\n", "out again\n"], _process())
    assert env.execute({"command": "ls -la"}) == {
        "output": "out\nerr\nout again\n",
        "returncode": 0,
        "exception_info": "",
    }
    assert world.execs[-1] == {
        "cmd": ["bash", "-lc", "ls -la"],
        "cwd": "/testbed",
        "env": {"HOST_TOKEN": "t", "PAGER": "cat"},
        "timeout_seconds": 60,
        "user": None,
    }
    RuntimeEnvironment(user="root").execute({"command": "id"}, cwd="/tmp", timeout=90)
    assert (world.execs[-1]["user"], world.execs[-1]["cwd"], world.execs[-1]["timeout_seconds"]) == ("root", "/tmp", 90)


def test_a_docker_image_is_imported_once_and_found_again(world):
    reference = "docker.io/swebench/sweb.eval.x86_64.django_1776_django-11099:latest"
    RuntimeEnvironment(image=reference)
    RuntimeEnvironment(image=reference)
    assert len(world.creates) == 1
    create = world.creates[0]
    assert create["image"] == reference
    assert create["name"].startswith("mini-swe-agent-sweb.eval.x86_64.django_1776_django-")
    assert "--" not in create["name"]
    assert len(create["name"]) <= 64
    assert world.sandboxes[0].fields["image"] == world.sandboxes[1].fields["image"] == "img_1"


def test_docker_prefix_is_stripped_and_runtime_image_wins(world):
    RuntimeEnvironment(image="docker://python:3.12")
    assert world.creates[0]["image"] == "python:3.12"
    RuntimeEnvironment(image="python:3.12", runtime_image="my-image:v1")
    assert world.sandboxes[1].fields["image"] == "my-image:v1" and len(world.creates) == 1


def test_a_failed_import_is_raised_then_imported_again(world):
    world.fail = True
    with pytest.raises(RuntimeError, match="no such image"):
        RuntimeEnvironment(image="broken:1")
    assert not world.sandboxes
    world.fail = False
    RuntimeEnvironment(image="broken:1")
    assert len(world.creates) == 2 and world.sandboxes[0].fields["image"] == "img_2"


def test_timeout_is_an_exception_result_with_partial_output(world):
    env = RuntimeEnvironment(timeout=5)
    world.next = (["partial"], _process("timed_out", None))
    result = env.execute({"command": "sleep 60"})
    assert (result["returncode"], result["output"], result["extra"]["exception_type"]) == (
        -1,
        "partial",
        "TimeoutExpired",
    )
    assert "timed out after 5 seconds" in result["exception_info"]


def test_a_signal_is_reported_as_a_shell_does(world):
    env = RuntimeEnvironment()
    world.next = ([], _process("killed", -15))
    assert env.execute({"command": "kill -TERM $$"})["returncode"] == 143
    world.next = (["no such file\n"], _process(exit_code=2))
    assert env.execute({"command": "ls nope"}) == {"output": "no such file\n", "returncode": 2, "exception_info": ""}


def test_submission_raises_submitted(world):
    env = RuntimeEnvironment()
    world.next = (["COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", "diff --git a b\n"], _process())
    with pytest.raises(Submitted) as raised:
        env.execute({"command": "git diff"})
    assert raised.value.messages[0]["extra"]["submission"] == "diff --git a b\n"


def test_api_errors_become_results_and_the_key_is_never_serialized(world):
    env = RuntimeEnvironment(api_key="secret-key")
    assert world.api_key == "secret-key"
    world.sandboxes[0].exec_stream = lambda *a, **k: (_ for _ in ()).throw(ConnectionError("reset"))
    result = env.execute({"command": "true"})
    assert result["returncode"] == -1 and "reset" in result["exception_info"]
    assert "secret-key" not in str(env.serialize()) and "secret-key" not in str(env.get_template_vars())


@pytest.mark.slow
@pytest.mark.skipif(not os.getenv("RUNTIME_API_KEY"), reason="RUNTIME_API_KEY not set")
def test_live():
    label = f"mini-swe-agent-live-{os.getpid()}-{int(time.time())}"
    env = RuntimeEnvironment(
        image="python:3.12-slim", cwd="/tmp", create={"labels": {"created_by": label}}, timeout=120
    )
    try:
        assert env.execute({"command": "id -un; pwd"})["output"] == "root\n/tmp\n"
        env.config.user = "nobody"
        assert env.execute({"command": "id -un; pwd"}, cwd="/")["output"] == "nobody\n/\n"
        assert env.execute({"command": "sleep 10"}, timeout=2)["returncode"] == -1
        time.sleep(65)
        assert env.execute({"command": "echo awake"}) == {"output": "awake\n", "returncode": 0, "exception_info": ""}
        assert env.execute({"command": "sleep 65; echo quiet"}) == {
            "output": "quiet\n",
            "returncode": 0,
            "exception_info": "",
        }
    finally:
        env.cleanup()
    left = Runtime().sandboxes.list(label=[f"created_by:{label}"]).auto_paging_iter()
    assert not [sandbox for sandbox in left if sandbox.state != "deleted"]
