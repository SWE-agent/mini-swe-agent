import json
import os
import subprocess
import sys
from pathlib import Path


def test_repeated_file_setup_reuses_handler_and_updates_level(tmp_path: Path):
    script = """
import json, logging, sys
from pathlib import Path
from minisweagent.utils.log import add_file_handler, logger
path = Path(sys.argv[1])
add_file_handler(path, print_path=False)
add_file_handler(str(path.parent / "." / path.name), level=logging.INFO, print_path=False)
logger.debug("filtered-debug-record")
logger.info("single-info-record")
handlers = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
for handler in handlers:
    handler.close()
print(json.dumps({"handlers": len(handlers)}))
"""
    path = tmp_path / "run.log"
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        env={**os.environ, "MSWEA_SILENT_STARTUP": "1"},
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert json.loads(result.stdout.splitlines()[-1])["handlers"] == 1
    assert path.read_text().count("single-info-record") == 1
    assert "filtered-debug-record" not in path.read_text()


def test_distinct_log_destinations_are_retained(tmp_path: Path):
    script = """
import sys
from minisweagent.utils.log import add_file_handler, logger
for path in sys.argv[1:]:
    add_file_handler(path, print_path=False)
logger.info("shared-record")
"""
    paths = [tmp_path / "first.log", tmp_path / "second.log"]
    subprocess.run(
        [sys.executable, "-c", script, *map(str, paths)],
        env={**os.environ, "MSWEA_SILENT_STARTUP": "1"},
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert all(path.read_text().count("shared-record") == 1 for path in paths)
