import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(("source",), [("string",), ("path",), ("search_directory",)])  # noqa: PT006
def test_home_relative_config_paths_load_the_requested_file(tmp_path: Path, source: str):
    config_path = tmp_path / "custom.yaml"
    config_path.write_text("agent:\n  step_limit: 7\n", encoding="utf-8")
    home_relative = "~/" + os.path.relpath(config_path, Path.home())
    script = """
import json, sys
from pathlib import Path
from minisweagent.config import get_config_from_spec
spec = Path(sys.argv[1]) if sys.argv[2] == "path" else sys.argv[1]
print(json.dumps(get_config_from_spec(spec)))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, "custom" if source == "search_directory" else home_relative, source],
        cwd=tmp_path.parent,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
            "MSWEA_CONFIG_DIR": str(Path(home_relative).parent),
            "MSWEA_SILENT_STARTUP": "1",
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout) == {"agent": {"step_limit": 7}}
