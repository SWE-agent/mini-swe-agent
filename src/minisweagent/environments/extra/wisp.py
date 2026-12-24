"""
[Wisp](https://github.com/MackenzieRouchdy/Wisp) is a rootless, daemonless Linux sandbox.
Every environment is one Wisp session with its own disposable overlay on a shared read-only root filesystem,
so parallel instances never see each other's changes.

!!! warning
    This environment is experimental and only works on Linux.
"""

import fcntl
import hashlib
import logging
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import wisp_sandbox as wisp
from pydantic import BaseModel

from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge

MAX_OUTPUT_BYTES = 1024 * 1024
"""Wisp keeps this much output per command and drops the rest."""


class WispEnvironmentConfig(BaseModel):
    image: str
    """Image in skopeo notation, e.g. `docker://docker.io/library/python:3.12`."""
    cwd: str = "/"
    """Working directory in which to execute commands."""
    env: dict[str, str] = {}
    """Environment variables to set in the sandbox."""
    forward_env: list[str] = []
    """Host environment variables to forward. `env` takes precedence."""
    timeout: int = 30
    """Timeout for executing commands in the sandbox."""
    interpreter: list[str] = ["bash", "-lc"]
    """Interpreter to use to execute commands. The command is appended as last argument."""
    executable: str | None = os.getenv("MSWEA_WISP_EXECUTABLE")
    """Path to the wisp binary. Default: `$WISP_BIN`, then `wisp` on the `PATH`."""
    skopeo_executable: str = os.getenv("MSWEA_SKOPEO_EXECUTABLE", "skopeo")
    """Path to skopeo, which downloads the images."""
    cache_dir: Path = Path(os.getenv("MSWEA_WISP_CACHE_DIR", Path.home() / ".cache" / "mini-swe-agent" / "wisp"))
    """Unpacked images are kept here and shared (read-only) between environments.
    An image is downloaded only once: delete its folder to pick up a changed tag."""
    pull_timeout: int = 1200
    """Timeout in seconds for downloading and for unpacking an image."""
    max_image_size: str = "20GiB"
    """Largest image to accept, compressed or unpacked."""
    session_timeout: int = 2 * 60 * 60
    """Max duration in seconds to keep the sandbox running."""
    memory: str = "4GiB"
    """Memory limit. Includes files written in the sandbox (see `disk`).
    Exceeding it ends the sandbox, so all later commands fail."""
    disk: str = "2GiB"
    """Limit for files written in the sandbox. They are kept in memory."""
    disk_inodes: int = 200_000
    pids: int = 1024
    cpu_percent: int = 100
    """CPU limit; 100 is one core."""
    network_allow: list[str] = []
    """`HOST[:PORT]` entries reachable through Wisp's proxy. The default is no network access."""
    loopback: bool = True
    """Let programs in the sandbox reach each other over localhost, e.g., tests that start a server."""


class WispEnvironment:
    def __init__(self, *, config_class: type = WispEnvironmentConfig, logger: logging.Logger | None = None, **kwargs):
        """Executes commands in a Wisp sandbox. See `WispEnvironmentConfig` for kwargs."""
        self.logger = logger or logging.getLogger("minisweagent.environment")
        self.config = config_class(**kwargs)
        self.wisp = wisp.Wisp(self.config.executable, require_features=["loopback"])
        forwarded = {key: os.environ[key] for key in self.config.forward_env if key in os.environ}
        self.session = self.wisp.session(
            rootfs=self._get_image(),
            workdir=self.config.cwd,
            env=forwarded | self.config.env,
            writable=["/"],
            limits=wisp.Limits(
                memory=self.config.memory,
                disk=self.config.disk,
                disk_inodes=self.config.disk_inodes,
                pids=self.config.pids,
                cpu_percent=self.config.cpu_percent,
                timeout_ms=self.config.session_timeout * 1000,
                idle_timeout_ms=self.config.session_timeout * 1000,
            ),
            network=wisp.Network(
                "proxy" if self.config.network_allow else "deny",
                allow=self.config.network_allow,
                loopback=self.config.loopback,
            ),
        )
        # Images rely on their runtime to provide the localhost entry
        setup = "grep -qs localhost /etc/hosts || echo '127.0.0.1 localhost' >> /etc/hosts"
        result = self.session.exec(["/bin/sh", "-c", setup], workdir="/")
        if result.exit_code != 0:
            raise RuntimeError(f"Error preparing sandbox: {result.stderr or result.error}")

    def _get_image(self) -> wisp.Image:
        """Download and unpack the image unless it is cached. Safe to call from parallel workers."""
        cache_dir = self.config.cache_dir.expanduser()
        cache_dir.mkdir(parents=True, exist_ok=True)
        image_dir = cache_dir / hashlib.sha256(self.config.image.encode()).hexdigest()[:16]
        with open(f"{image_dir}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if image_dir.exists():
                return wisp.Image.from_dir(image_dir)
            download_dir = Path(tempfile.mkdtemp(prefix="download-", dir=cache_dir))
            try:
                cmd = [self.config.skopeo_executable, "copy", self.config.image, f"oci:{download_dir}/image:latest"]
                subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=self.config.pull_timeout)
                return self.wisp.import_image(
                    download_dir / "image",
                    image_dir,
                    max_image_bytes=self.config.max_image_size,
                    max_rootfs_bytes=self.config.max_image_size,
                    max_rootfs_files=2_000_000,
                    timeout=self.config.pull_timeout,
                )
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"Error downloading image {self.config.image}: {e.stderr}") from e
            finally:
                shutil.rmtree(download_dir, ignore_errors=True)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Execute a command in the sandbox and return the result as a dict."""
        timeout = timeout or self.config.timeout
        # Wisp captures stdout and stderr separately; merge them inside the sandbox to keep their order
        wrapper = 'export HOME="${HOME:-/root}"; exec "$@" 2>&1'
        try:
            result = self.session.exec(
                ["/bin/sh", "-c", wrapper, "sh", *self.config.interpreter, action.get("command", "")],
                workdir=cwd or self.config.cwd,
                timeout_ms=timeout * 1000,
            )
        except ValueError as e:  # the command can't be sent, e.g., because it contains a NUL byte
            return self._error_output("", type(e).__name__, str(e))
        # stderr only has Wisp's own messages, e.g., if the working directory doesn't exist
        output = {"output": result.stdout + result.stderr, "returncode": result.exit_code, "exception_info": ""}
        if result.status not in ("exited", "signaled"):
            message = f"timed out after {timeout} seconds" if result.status == "timeout" else result.error
            exception_type = "TimeoutExpired" if result.status == "timeout" else result.status
            output = self._error_output(output["output"], exception_type, message or result.status)
        if len(result.stdout.encode()) >= MAX_OUTPUT_BYTES:
            notice = "The output reached the limit of 1 MiB and the rest was dropped. Write large output to a file."
            output["exception_info"] = f"{output['exception_info']}\n{notice}".strip()
            return output  # never accept an incomplete submission
        self._check_finished(output)
        return output

    def _error_output(self, output: str, exception_type: str, message: str) -> dict[str, Any]:
        return {
            "output": output,
            "returncode": -1,
            "exception_info": f"An error occurred while executing the command: {message}",
            "extra": {"exception_type": exception_type, "exception": message},
        }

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

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(self.config.model_dump(mode="json"), platform.uname()._asdict(), kwargs)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }

    def cleanup(self):
        """Stop the sandbox and discard its files."""
        if getattr(self, "session", None) is not None:  # not set if init fails early
            self.session.kill()
            self.session = None

    def __del__(self):
        """Cleanup sandbox when object is destroyed."""
        self.cleanup()
