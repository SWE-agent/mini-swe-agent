"""Run a project check before accepting a local submission."""

from typing import Any

from pydantic import Field

from minisweagent.environments.local import LocalEnvironment, LocalEnvironmentConfig
from minisweagent.exceptions import Submitted


class CheckedLocalEnvironmentConfig(LocalEnvironmentConfig):
    submission_check: str = Field(pattern=r"\S")
    check_timeout: int = Field(default=300, gt=0)


class CheckedLocalEnvironment(LocalEnvironment):
    def __init__(self, **kwargs):
        super().__init__(config_class=CheckedLocalEnvironmentConfig, **kwargs)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        try:
            return super().execute(action, cwd, timeout=timeout)
        except Submitted:
            # Prefix stdout so a test printing the submit marker cannot replace the original submission.
            result = super().execute(
                {"command": f"echo Checking submission...\n{self.config.submission_check}"},
                cwd,
                timeout=self.config.check_timeout,
            )
            if result["returncode"] == 0:
                raise
            result["output"] = f"Submission blocked by {self.config.submission_check}:\n{result['output']}"
            return result
