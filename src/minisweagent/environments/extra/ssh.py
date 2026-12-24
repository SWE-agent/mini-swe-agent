"""
This environment uses ssh to execute commands in a remote or sandboxed environment.

!!! warning
    This environment is experimental.

!!! warning
    This environment is not supported on Windows.
"""

import platform
import shlex
import subprocess

from pydantic import BaseModel

from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge


class SSHEnvironmentConfig(BaseModel):
    host: str = ""
    user: str = ""
    cwd: str = ""
    env: dict[str, str] = {}
    timeout: int = 30


class SSHEnvironment:
    def __init__(self, *, config_class: type = SSHEnvironmentConfig, **kwargs):
        self.config = config_class(**kwargs)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        cmd = action.get("command", "")
        envcmd = cmd
        if self.config.env:
            envcmd = " ".join(f"{shlex.quote(k)}={shlex.quote(v)}" for k, v in self.config.env.items()) + " " + cmd
        cwd = cwd or self.config.cwd
        remotecmd = f"cd {shlex.quote(cwd)} && {envcmd}" if cwd else envcmd
        timeout = timeout or self.config.timeout
        target = f"{self.config.user}@{self.config.host}" if self.config.user else self.config.host
        sshcmd = ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={self.config.timeout}"] + [target, remotecmd]

        try:
            r = subprocess.run(sshcmd, capture_output=True, text=True, timeout=timeout)
            output = {"output": r.stdout + r.stderr, "returncode": r.returncode, "exception_info": ""}
        except subprocess.SubprocessError as e:
            raw_output = getattr(e, "output", None)
            raw_output = (
                raw_output.decode("utf-8", errors="replace") if isinstance(raw_output, bytes) else (raw_output or "")
            )
            e.cmd = cmd  # do not show ssh command to model in error message
            output = {
                "output": raw_output,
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

    def get_template_vars(self, **kwargs):
        return recursive_merge(self.config.model_dump(), platform.uname()._asdict(), kwargs)

    def serialize(self):
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }
