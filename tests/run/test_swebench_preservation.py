import json
import subprocess
import sys

import pytest

from minisweagent import package_dir
from minisweagent.exceptions import FormatError, TimeExceeded
from minisweagent.models.test_models import DeterministicModel, make_output
from minisweagent.run.benchmarks.swebench import process_instance
from minisweagent.run.benchmarks.utils.batch_progress import RunBatchProgressManager


class FaultModel(DeterministicModel):
    def __init__(self, *, failure: str = "", **kwargs):
        super().__init__(**kwargs)
        self.failure = failure

    def query(self, messages: list[dict], **kwargs) -> dict:
        if self.current_index >= 0:
            if self.failure == "RepeatedFormatError":
                raise FormatError({"role": "user", "content": "Invalid action", "extra": {}})
            if self.failure == "TimeExceeded":
                raise TimeExceeded(
                    {
                        "role": "exit",
                        "content": "TimeExceeded",
                        "extra": {"exit_status": "TimeExceeded", "submission": ""},
                    }
                )
            if self.failure == "RuntimeError":
                raise RuntimeError("offline test failure")
        return super().query(messages, **kwargs)


@pytest.fixture
def recovery_run(tmp_path):
    repo = tmp_path / "repo"
    subprocess.run(
        [
            "git",
            "clone",
            "--quiet",
            "--shared",
            "--config",
            "core.autocrlf=false",
            str(package_dir.parent.parent),
            str(repo),
        ],
        check=True,
    )
    instance = {"instance_id": "recovery-test", "problem_statement": "Offline recovery test"}
    edit = "from pathlib import Path; p=Path('README.md'); p.write_bytes(p.read_bytes()+b'\\nrecovery-test\\n')"

    def run(*, salvage=True, failure="", agent_config=None, finish=None, break_git=False, staged=False):
        code = edit
        if break_git:
            code += "; import shutil; shutil.rmtree('.git'); Path('.git').write_text('invalid repository')"
        if staged:
            code += (
                "; import subprocess; subprocess.run(['git', 'add', 'README.md'], check=True)"
                "; Path('untracked.txt').write_text('not a submitted source file')"
            )
        outputs = [make_output("", [{"command": f'"{sys.executable}" -c "{code}"'}])]
        if finish is not None:
            outputs.append(make_output("", [{"command": finish}]))
        config = {
            "agent": {
                "system_template": "test",
                "instance_template": "{{task}}",
                "cost_limit": 0,
                **(agent_config or {}),
            },
            "environment": {"environment_class": "local", "cwd": str(repo)},
            "model": {
                "model_name": "deterministic",
                "model_class": f"{__name__}.FaultModel",
                "outputs": outputs,
                "failure": failure,
            },
        }
        if salvage is not None:
            config["run"] = {"salvage_on_failure": salvage}
        report = tmp_path / "statuses.yaml"
        progress = RunBatchProgressManager(1, report)
        process_instance(instance, tmp_path, config, progress)
        trajectory = json.loads((tmp_path / "recovery-test" / "recovery-test.traj.json").read_text())
        prediction = json.loads((tmp_path / "preds.json").read_text())["recovery-test"]["model_patch"]
        assert progress.n_completed == 1
        assert trajectory["info"]["exit_status"] in report.read_text()
        return trajectory, prediction

    return repo, run


@pytest.mark.parametrize(
    ("failure", "agent_config", "status"),
    [
        ("", {"step_limit": 1}, "LimitsExceeded"),
        ("", {"cost_limit": 1}, "LimitsExceeded"),
        ("RepeatedFormatError", {}, "RepeatedFormatError"),
        ("TimeExceeded", {}, "TimeExceeded"),
        ("RuntimeError", {}, "RuntimeError"),
    ],
)
def test_salvages_failed_run_without_changing_exit(recovery_run, failure, agent_config, status):
    repo, run = recovery_run
    trajectory, prediction = run(failure=failure, agent_config=agent_config)
    expected = subprocess.run(
        ["git", "diff", "--binary", "HEAD", "--"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout
    assert prediction == expected
    assert "+recovery-test" in prediction
    assert trajectory["info"]["submission"] == prediction
    assert trajectory["info"]["exit_status"] == status
    assert trajectory["info"]["submission_source"] == "working_tree"
    assert trajectory["messages"][-1]["extra"]["submission"] == ""


@pytest.mark.parametrize(("salvage", "failure"), [(None, "RuntimeError"), (False, "RepeatedFormatError")])
def test_salvage_is_opt_in(recovery_run, salvage, failure):
    _, run = recovery_run
    trajectory, prediction = run(salvage=salvage, failure=failure)
    assert prediction == trajectory["info"]["submission"] == ""
    assert trajectory["info"]["exit_status"] == failure
    assert "submission_source" not in trajectory["info"]


@pytest.mark.parametrize(("submitted", "break_git"), [("curated", False), ("", True)])
def test_salvage_keeps_legitimate_submission(recovery_run, submitted, break_git):
    _, run = recovery_run
    finish = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" + (" && echo curated" if submitted else "")
    trajectory, prediction = run(finish=finish, break_git=break_git)
    assert prediction.strip() == submitted
    assert trajectory["info"]["exit_status"] == "Submitted"
    assert trajectory["info"]["submission"] == prediction
    assert "submission_source" not in trajectory["info"]
    assert "submission_extraction_error" not in trajectory["info"]


def test_salvage_failure_keeps_original_exit_and_saves_results(recovery_run):
    _, run = recovery_run
    trajectory, prediction = run(failure="RuntimeError", break_git=True)
    assert prediction == trajectory["info"]["submission"] == ""
    assert trajectory["info"]["exit_status"] == "RuntimeError"
    assert trajectory["info"]["exception_str"] == "offline test failure"
    assert "offline test failure" in trajectory["info"]["traceback"]
    assert "git" in trajectory["info"]["submission_extraction_error"].lower()
    assert "submission_source" not in trajectory["info"]


def test_salvage_includes_staged_changes_without_staging_untracked_files(recovery_run):
    repo, run = recovery_run
    trajectory, prediction = run(agent_config={"step_limit": 1}, staged=True)
    assert "+recovery-test" in prediction
    assert "untracked.txt" not in prediction
    assert trajectory["info"]["exit_status"] == "LimitsExceeded"
    assert (
        "M  README.md"
        in subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True).stdout
    )
    assert (repo / "untracked.txt").exists()
