import json
import os
import subprocess
import sys

import yaml

from minisweagent.config import get_config_from_spec


def test_config_file_path_containing_equals(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_dir = tmp_path / "run=baseline"
    config_dir.mkdir()
    for config in (config_dir / "settings.yaml", tmp_path / "run=baseline.yaml"):
        config.write_text("agent:\n  step_limit: 7\n", encoding="utf-8")
        expected = {"agent": {"step_limit": 7}}
        assert get_config_from_spec(str(config)) == get_config_from_spec(config) == expected
        assert get_config_from_spec(str(config.relative_to(tmp_path))) == expected


def test_config_override_with_equals_in_value(tmp_path):
    value = str(tmp_path / "run=baseline" / "settings.yaml")
    assert get_config_from_spec(f"model.model_name={value}") == {"model": {"model_name": value}}
    assert get_config_from_spec("model.model_name=provider/name=v1") == {"model": {"model_name": "provider/name=v1"}}
    long_value = "x" * 1024 + ".yaml"
    assert get_config_from_spec(f"agent.system_template={long_value}") == {"agent": {"system_template": long_value}}
    assert get_config_from_spec('model.model_kwargs={"tag":"a=b"}') == {"model": {"model_kwargs": {"tag": "a=b"}}}


def test_cli_loads_config_path_with_equals(tmp_path):
    config = tmp_path / "run=baseline.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "agent": {"system_template": "system", "instance_template": "{{ task }}", "step_limit": 2},
                "model": {
                    "outputs": [
                        {
                            "role": "assistant",
                            "content": "submit",
                            "extra": {
                                "actions": [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}],
                                "cost": 0,
                            },
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "traj.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "minisweagent.run.mini",
            "-c",
            str(config),
            "-c",
            "agent.step_limit=3",
            "-m",
            "deterministic",
            "--model-class",
            "deterministic",
            "--agent-class",
            "default",
            "-t",
            "test",
            "-o",
            str(output),
        ],
        env={
            **os.environ,
            "MSWEA_CONFIGURED": "1",
            "MSWEA_SILENT_STARTUP": "1",
            "MSWEA_GLOBAL_CONFIG_DIR": str(tmp_path / "global"),
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    info = json.loads(output.read_text(encoding="utf-8"))["info"]
    assert info["exit_status"] == "Submitted"
    assert info["config"]["agent"]["step_limit"] == 3
