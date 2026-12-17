import hashlib
import logging
import os
import platform
import re
from typing import Any

from blinkvm import CommandExitException, Sandbox, Template
from pydantic import BaseModel

from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge


class BlinkVMEnvironmentConfig(BaseModel):
    image: str
    """Docker image to run, e.g. `docker.io/swebench/sweb.eval.x86_64.django_1776_django-11099:latest`.
    The first run builds a BlinkVM template from it, later runs start from that template.
    """
    template: str = ""
    """BlinkVM template to start from. Defaults to a name derived from `image`."""
    cwd: str = "/"
    """Working directory in which to execute commands."""
    env: dict[str, str] = {}
    """Environment variables to set in the sandbox."""
    forward_env: list[str] = []
    """Environment variables to forward to the sandbox.
    Variables are only forwarded if they are set in the host environment.
    In case of conflict with `env`, the `env` variables take precedence.
    """
    timeout: int = 30
    """Timeout for executing commands in the sandbox."""
    interpreter: list[str] = ["bash", "-lc"]
    """Interpreter to use to execute commands. The command is appended as its last argument."""
    user: str = "root"
    """User to execute commands as."""
    cpu_count: int = 2
    """vCPUs of the template's sandboxes. Only used when the template is built."""
    memory_mb: int = 4096
    """Memory of the template's sandboxes in MiB. Only used when the template is built."""
    build_timeout: int = 1800
    """Timeout in seconds for building the template."""
    sandbox_timeout: int = 7200
    """Seconds after which BlinkVM deletes the sandbox, in case `cleanup` never runs."""


def template_name(image: str) -> str:
    """Maps an image to a valid template name (lowercase letters, digits and dashes, at most 63 characters)."""
    prefix = re.sub(r"[^a-z0-9]+", "-", image.lower().removeprefix("docker.io/")).strip("-")[:54].strip("-")
    return f"{prefix}-{hashlib.sha256(image.encode()).hexdigest()[:8]}"


class BlinkVMEnvironment:
    def __init__(
        self,
        *,
        config_class: type = BlinkVMEnvironmentConfig,
        logger: logging.Logger | None = None,
        **kwargs,
    ):
        """This class executes bash commands in a [BlinkVM](https://blinkvm.dev) sandbox, a Linux microVM,
        using the [blinkvm](https://pypi.org/project/blinkvm/) SDK. Reads the API key from `BLINK_SANDBOX_API_KEY`.
        See `BlinkVMEnvironmentConfig` for keyword arguments.
        """
        self.logger = logger or logging.getLogger("minisweagent.environment")
        self.sandbox = None
        self.config = config_class(**kwargs)
        self.sandbox = Sandbox.create(self._get_template(), timeout=self.config.sandbox_timeout)
        self.logger.info(f"Started BlinkVM sandbox {self.sandbox.sandbox_id}")

    def _get_template(self) -> str:
        """Returns the template to start from, building it from `image` if it does not exist yet."""
        name = self.config.template or template_name(self.config.image)
        if not Template.exists(name):
            self.logger.info(f"Building BlinkVM template {name} from {self.config.image}")
            Template.build(
                Template().from_image(self.config.image),
                name,
                cpu_count=self.config.cpu_count,
                memory_mb=self.config.memory_mb,
                timeout=self.config.build_timeout,
            )
        return name

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(self.config.model_dump(), platform.uname()._asdict(), kwargs)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Execute a command in the sandbox and return the result as a dict."""
        command = action.get("command", "")
        env = {k: v for k in self.config.forward_env if (v := os.getenv(k)) is not None} | self.config.env
        try:
            # Like `docker exec`: no shell around the interpreter, stderr merged into stdout in write order.
            result = self.sandbox.commands.run(
                ["sh", "-c", 'exec "$@" 2>&1', "sh", *self.config.interpreter, command],
                user=self.config.user,
                cwd=cwd or self.config.cwd,
                envs=env or None,
                timeout=timeout or self.config.timeout,
            )
            output = {"output": result.stdout, "returncode": result.exit_code, "exception_info": ""}
        except CommandExitException as e:
            output = {"output": e.stdout, "returncode": e.exit_code, "exception_info": ""}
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
        """Delete the sandbox."""
        if self.sandbox is not None:
            self.sandbox.kill()
            self.sandbox = None

    def __del__(self):
        """Delete the sandbox when the object is destroyed."""
        self.cleanup()
