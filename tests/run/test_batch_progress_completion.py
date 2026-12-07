from concurrent.futures import ThreadPoolExecutor

import pytest
import yaml

from minisweagent.run.benchmarks.utils.batch_progress import RunBatchProgressManager


def test_exception_after_completion_does_not_double_count(tmp_path):
    report = tmp_path / "report.yaml"
    report.mkdir()
    manager = RunBatchProgressManager(1, report)
    manager.on_instance_start("task")
    with pytest.raises(IsADirectoryError):
        manager.on_instance_end("task", "Submitted")
    report.rmdir()
    manager.on_uncaught_exception("task", IsADirectoryError("Cannot save report"))
    assert manager.n_completed == 1
    assert manager._main_progress_bar.tasks[0].completed == 1
    assert manager._get_overview_data() == {"instances_by_exit_status": {"Uncaught IsADirectoryError": ["task"]}}
    assert yaml.safe_load(report.read_text()) == manager._get_overview_data()
    assert not manager._task_progress_bar.tasks
    assert not manager._spinner_tasks


def test_duplicate_completions_from_workers_count_each_instance_once(tmp_path):
    manager = RunBatchProgressManager(3, tmp_path / "report.yaml")
    for name in ("first", "second", "third"):
        manager.on_instance_start(name)
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda name: manager.on_instance_end(name, "Submitted"), ["first", "second", "third"] * 4))
    assert manager.n_completed == 3
    assert manager._main_progress_bar.tasks[0].completed == 3
    assert sorted(manager._instances_by_exit_status["Submitted"]) == ["first", "second", "third"]
    assert not manager._task_progress_bar.tasks
    assert not manager._spinner_tasks
