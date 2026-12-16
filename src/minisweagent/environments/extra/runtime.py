import hashlib
import logging
import os
import platform
import re
import threading
import time
from typing import Any

from pydantic import BaseModel
from withruntime import NotFoundError, Runtime, adapters

from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge

_POLL_SECONDS = 5
_IMAGE_LOCKS: dict[str, threading.Lock] = {}


class RuntimeEnvironmentConfig(BaseModel):
    image: str | None = None
    """Docker image to run in, such as a SWE-bench image. Imported once into a Runtime image
    named after the reference, and found again by that name, so later instances start at once."""
    runtime_image: str | None = None
    """An existing Runtime image (id, name or name:version) to start from instead of `image`.
    With neither, the sandbox uses Runtime's default image (Ubuntu 24.04 with Python, Node.js and git)."""
    cwd: str = "/"
    """Working directory in which to execute commands."""
    env: dict[str, str] = {}
    """Environment variables to set for every command."""
    forward_env: list[str] = []
    """Environment variables to forward to the sandbox.
    Variables are only forwarded if they are set in the host environment.
    In case of conflict with `env`, the `env` variables take precedence.
    """
    timeout: int = 60
    """Timeout in seconds for executing each command."""
    interpreter: list[str] = ["bash", "-lc"]
    """Interpreter to execute commands with. The command is appended as its last argument."""
    user: str | None = None
    """User to run commands as, such as `root`. The image's own user (root when it names none) when unset."""
    vcpu: int | None = None
    """vCPUs for the sandbox. Runtime's default when unset."""
    memory_gb: float | None = None
    """Memory for the sandbox in GB. Runtime's default when unset."""
    create: dict[str, Any] = {}
    """Any other `sandboxes.create` field, such as `disk_gb` or `network`."""
    api_key: str | None = None
    """Runtime API key. Defaults to `RUNTIME_API_KEY`, then the key `withruntime login` saved."""


class RuntimeEnvironment:
    def __init__(
        self,
        *,
        config_class: type = RuntimeEnvironmentConfig,
        logger: logging.Logger | None = None,
        **kwargs,
    ):
        """Executes bash commands in a [Runtime](https://withruntime.com) sandbox, a microVM with
        its own Linux kernel, using the [withruntime](https://pypi.org/project/withruntime/) SDK.
        See `RuntimeEnvironmentConfig` for keyword arguments.
        """
        self.logger = logger or logging.getLogger("minisweagent.environment")
        self.config = config_class(**kwargs)
        self.sandbox = self.lease = None
        self.client = Runtime(api_key=self.config.api_key)
        asked = {"vcpu": self.config.vcpu, "memory_gb": self.config.memory_gb, "image": self._image()}
        fields, renew = adapters.create_fields(
            {**{k: v for k, v in asked.items() if v is not None}, **self.config.create}, "mini-swe-agent"
        )
        self.sandbox = self.client.sandboxes.create(**fields)
        self.lease = adapters.Lease(self.sandbox) if renew else None

    def _image(self) -> str | None:
        if self.config.runtime_image or not self.config.image:
            return self.config.runtime_image
        reference = self.config.image.removeprefix("docker://")
        base = reference.rsplit("/", 1)[-1].split(":", 1)[0].split("@", 1)[0]
        digest = hashlib.sha256(reference.encode()).hexdigest()[:12]
        name = re.sub(r"[^a-z0-9._-]+", "-", f"mini-swe-agent-{base.lower()[:36].rstrip('-._')}-{digest}")
        with _IMAGE_LOCKS.setdefault(name, threading.Lock()):
            try:
                image = self.client.images.get(name)
            except NotFoundError:
                image = None
            if image is None or image.state not in ("ready", "making"):
                self.logger.info(f"Importing {reference} into the Runtime image {name}")
                image = self.client.images.create(image=reference, name=name)
            while image.state == "making":
                time.sleep(_POLL_SECONDS)
                image = self.client.images.get(image.id)
        if image.state != "ready":
            raise RuntimeError(f"Runtime could not import {reference} ({image.state}): {image.error}")
        return image.id

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(self.config.model_dump(exclude={"api_key"}), platform.uname()._asdict(), kwargs)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json", exclude={"api_key"}),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Execute a command in the sandbox and return the raw output, stdout and stderr in the order written."""
        env = {k: v for k in self.config.forward_env if (v := os.getenv(k)) is not None} | self.config.env
        timeout = timeout or self.config.timeout
        try:
            stream = self.sandbox.exec_stream(
                [*self.config.interpreter, action.get("command", "")],
                cwd=cwd or self.config.cwd,
                env=env or None,
                timeout_seconds=timeout,
                user=self.config.user,
            )
            text = "".join(chunk.text for chunk in stream)
            process = stream.wait()
            if process.state == "timed_out":
                output = {
                    "output": text,
                    "returncode": -1,
                    "exception_info": f"An error occurred while executing the command: timed out after {timeout} seconds",
                    "extra": {"exception_type": "TimeoutExpired", "exception": f"timed out after {timeout} seconds"},
                }
            else:
                code = process.exit_code
                # Runtime reports a command a signal ended as the negative signal number; a shell says 128 + n.
                returncode = -1 if code is None else (128 - code if code < 0 else code)
                output = {"output": text, "returncode": returncode, "exception_info": ""}
        except Exception as e:
            output = {
                "output": "",
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }
        self._check_finished(output)
        return output

    def _check_finished(self, output: dict):
        """Raises Submitted if the output indicates task completion."""
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
            submission = "".join(lines[1:])
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )

    def cleanup(self):
        """Delete the sandbox. Its lease deletes it within ten minutes if this never runs."""
        sandbox, self.sandbox = getattr(self, "sandbox", None), None
        if getattr(self, "lease", None) is not None:
            self.lease.end()
        if sandbox is None:
            return
        try:
            adapters.delete(sandbox)
        except Exception as e:
            self.logger.warning(f"Could not delete Runtime sandbox {sandbox.id}: {e}")

    def __del__(self):
        self.cleanup()
