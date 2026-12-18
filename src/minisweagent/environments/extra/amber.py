import atexit
import logging
import os
import platform
import secrets
import subprocess
import weakref
from contextlib import ExitStack
from typing import Any

from amber_sdk import AmberClient
from pydantic import BaseModel, Field, SecretStr

from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge

_LIVE: "weakref.WeakSet[AmberEnvironment]" = weakref.WeakSet()


class AmberEnvironmentConfig(BaseModel):
    size: str = "mu"
    """Sandbox size: `mu` (1 vCPU, 2 GiB), `s` (2 vCPUs, 4 GiB), `m` (4 vCPUs, 8 GiB) or `l` (8 vCPUs, 16 GiB)."""
    template: str | None = None
    """Amber template to start the sandbox from. Defaults to the template of `size`."""
    network: str | None = "public"
    """`public` gives the sandbox outbound internet access. `None` leaves the network to Amber's default."""
    cwd: str = "/"
    """Working directory in which to execute commands."""
    env: dict[str, str] = {}
    """Environment variables to set for every command."""
    forward_env: list[str] = []
    """Environment variables to forward to the sandbox.
    Variables are only forwarded if they are set in the host environment.
    In case of conflict with `env`, the `env` variables take precedence.
    """
    timeout: int = 30
    """Timeout in seconds for executing each command."""
    interpreter: list[str] = ["bash", "-lc"]
    """Interpreter to execute commands with. The command is appended as its last argument."""
    user: str | None = None
    """User to run commands as: `agent` or `owner`. `None` runs them as `agent`, the sandbox's default."""
    ttl_seconds: int = 600
    """Lease kept ahead while the environment is open. If this process dies without cleaning up,
    Amber deletes the sandbox when the lease runs out."""
    api_key: SecretStr | None = Field(default=None, exclude=True)
    """Amber API key. Defaults to `AMBER_API_KEY`, then `~/.amber/key`, which `amber login` writes."""
    site_url: str | None = None
    """Amber site URL. Defaults to `AMBER_SITE_URL`, then the one in `~/.amber/door`, then https://sandbox.agent.cloud."""


class AmberEnvironment:
    def __init__(
        self,
        *,
        config_class: type = AmberEnvironmentConfig,
        logger: logging.Logger | None = None,
        **kwargs,
    ):
        """Executes bash commands in an [Amber](https://sandbox.agent.cloud) sandbox, a Firecracker microVM,
        using the [amber-sandbox](https://pypi.org/project/amber-sandbox/) SDK.
        See `AmberEnvironmentConfig` for keyword arguments.
        """
        self.logger = logger or logging.getLogger("minisweagent.environment")
        self.config = config_class(**kwargs)
        self.sandbox = None
        self._lease = ExitStack()
        api_key = self.config.api_key.get_secret_value() if self.config.api_key else None
        # Each environment reads the key and site when it starts, and closes its own client at cleanup.
        self._client = AmberClient(api_key, site_url=self.config.site_url)
        create_id = secrets.token_hex(8)
        try:
            try:
                self.sandbox = self._client.create(
                    self.config.size,
                    template=self.config.template,
                    network=self.config.network,
                    labels={"created_by": "mini-swe-agent", "create_id": create_id},
                    ttl_seconds=self.config.ttl_seconds,
                )
            except BaseException:
                # The site can place a sandbox and still fail the create. Find it by its label and delete it.
                self._delete_orphans(create_id)
                raise
            _LIVE.add(self)
            self._lease.enter_context(self.sandbox.lease_heartbeat(self.config.ttl_seconds))
        except BaseException:
            self.cleanup()
            raise
        self.logger.info(f"Started Amber sandbox {self.sandbox.id}")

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
        timeout = timeout or self.config.timeout
        assert self.sandbox is not None, "Amber sandbox was already cleaned up"
        env = {k: v for k in self.config.forward_env if (v := os.getenv(k)) is not None} | self.config.env
        try:
            # `sh` sends stderr into stdout, so the output keeps the order in which the command wrote it.
            result = self.sandbox.exec(
                ["sh", "-c", 'exec "$@" 2>&1', "sh", *self.config.interpreter, command],
                cwd=cwd or self.config.cwd,
                env=env or None,
                user=self.config.user,
                timeout=timeout,
            )
            text = result.stdout_text + result.stderr_text
            if result.timed_out:
                raise subprocess.TimeoutExpired(command, timeout, output=text)
            output = {"output": text, "returncode": result.returncode, "exception_info": ""}
        except Exception as e:
            output = {
                "output": getattr(e, "output", None) or "",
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

    def _delete_orphans(self, create_id: str):
        try:
            for info in self._client.list(labels={"create_id": create_id}):
                if info.state not in ("deleting", "deleted"):
                    self._client.delete(info.id)
        except Exception as e:
            self.logger.warning(f"Could not look for an Amber sandbox left by a failed create: {e}. Its lease ends it.")

    def cleanup(self):
        """Delete the sandbox and close the client.

        If this never runs, Amber deletes the sandbox when its lease runs out.
        """
        sandbox, self.sandbox = getattr(self, "sandbox", None), None
        client, self._client = getattr(self, "_client", None), None
        try:
            if sandbox is not None:
                self._lease.close()
                try:
                    sandbox.delete()
                except Exception as e:
                    self.logger.warning(
                        f"Could not delete Amber sandbox {sandbox.id}: {e}. "
                        f"Amber deletes it when its lease runs out, within {self.config.ttl_seconds} seconds."
                    )
        finally:
            if client is not None:
                client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.cleanup()

    def __del__(self):
        self.cleanup()


@atexit.register
def _cleanup_all():
    for environment in list(_LIVE):
        environment.cleanup()
