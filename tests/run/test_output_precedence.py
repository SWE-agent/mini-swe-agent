import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(("configured", "explicit"), [(True, False), (False, False), (None, False), (True, True)])
def test_cli_output_preserves_config_until_explicitly_overridden(
    tmp_path: Path, configured: bool | None, explicit: bool
):
    config = {
        "agent": {"agent_class": "default", "system_template": "Ready", "instance_template": "{{ task }}"},
        "model": {
            "model_class": "deterministic",
            "model_name": "deterministic",
            "outputs": [
                {
                    "role": "assistant",
                    "content": "Done",
                    "extra": {
                        "actions": [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}],
                        "cost": 0,
                    },
                }
            ],
        },
    }
    if configured is not False:
        config["agent"]["output_path"] = str(tmp_path / "configured.json") if configured else None
    config_path = tmp_path / "config.yaml"
    config_path.write_text(json.dumps(config))
    args = [sys.executable, "-m", "minisweagent.run.mini", "-c", str(config_path), "-t", "Finish"]
    if explicit:
        args.extend(["-o", str(tmp_path / "explicit.json")])
    result = subprocess.run(
        args,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
            "MSWEA_GLOBAL_CONFIG_DIR": str(tmp_path / "global"),
            "MSWEA_CONFIGURED": "true",
            "MSWEA_SILENT_STARTUP": "1",
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    expected = (
        tmp_path / "explicit.json"
        if explicit
        else tmp_path / "configured.json"
        if configured
        else tmp_path / "global" / "last_mini_run.traj.json"
        if configured is False
        else None
    )
    paths = [tmp_path / "explicit.json", tmp_path / "configured.json", tmp_path / "global" / "last_mini_run.traj.json"]
    assert [path for path in paths if path.exists()] == ([expected] if expected else [])
    if expected:
        assert json.loads(expected.read_text())["info"]["exit_status"] == "Submitted"
