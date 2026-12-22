import json
import tempfile
from pathlib import Path

import pytest
import yaml

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicModel, make_output
from minisweagent.run.benchmarks.swebench import process_instance
from minisweagent.run.benchmarks.utils.batch_progress import RunBatchProgressManager


def test_submission_survives_failed_final_save(tmp_path, caplog):
    submit = "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\npatch\\n'"
    agent = DefaultAgent(
        DeterministicModel(outputs=[make_output("submit", [{"command": submit}])]),
        LocalEnvironment(),
        system_template="system",
        instance_template="{{task}}",
        output_path=tmp_path,
    )
    assert agent.run("task")["submission"] == "patch\n"
    assert "Failed to save trajectory" in caplog.text
    with pytest.raises(OSError):
        agent.save(tmp_path)


@pytest.mark.parametrize(
    ("outputs", "error"), [([make_output("look", [{"command": "pwd"}])], OSError), ([], IndexError)]
)
def test_checkpoint_failure_propagates_without_masking_a_model_error(tmp_path, outputs, error):
    agent = DefaultAgent(
        DeterministicModel(outputs=outputs),
        LocalEnvironment(),
        system_template="system",
        instance_template="{{task}}",
        output_path=tmp_path,
    )
    with pytest.raises(error):
        agent.run("task")


def test_swebench_records_prediction_when_trajectory_write_fails(tmp_path, caplog):
    submit = "mkdir -p demo/demo.traj.json && printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\npatch\\n'"
    config = {
        "model": {
            "model_class": "deterministic",
            "model_name": "deterministic",
            "outputs": [make_output("submit", [{"command": submit}])],
        },
        "environment": {"environment_class": "local", "cwd": str(tmp_path)},
        "agent": {"system_template": "system", "instance_template": "{{task}}"},
    }
    report = tmp_path / "report.yaml"
    predictions = tmp_path / "preds.json"
    predictions.write_text('{"previous": {"model_patch": "keep"}}')
    process_instance(
        {"instance_id": "demo", "problem_statement": "task"}, tmp_path, config, RunBatchProgressManager(1, report)
    )
    assert "Failed to save trajectory" in caplog.text
    saved = json.loads(predictions.read_text())
    assert saved["demo"]["model_patch"] == "patch\n"
    assert saved["previous"]["model_patch"] == "keep"
    assert yaml.safe_load(report.read_text())["instances_by_exit_status"] == {"Submitted": ["demo"]}


def test_agent_save_includes_class_names():
    """Test that agent.save includes the full class names with import paths."""
    config_path = Path("src/minisweagent/config/default.yaml")
    with open(config_path) as f:
        default_config = yaml.safe_load(f)["agent"]

    model = DeterministicModel(outputs=[make_output("echo 'test'", [])])
    env = LocalEnvironment()
    agent = DefaultAgent(model, env, **default_config)

    agent.add_messages({"role": "system", "content": "test system message"})
    agent.add_messages({"role": "user", "content": "test user message"})

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / "test_trajectory.json"

        agent.save(temp_path, {"info": {"exit_status": "Submitted", "submission": "test result"}})

        with temp_path.open() as f:
            saved_data = json.load(f)

        assert "info" in saved_data
        assert "config" in saved_data["info"]

        config = saved_data["info"]["config"]

        assert "agent_type" in config
        assert "model_type" in config
        assert "environment_type" in config

        assert config["agent_type"] == "minisweagent.agents.default.DefaultAgent"
        assert config["model_type"] == "minisweagent.models.test_models.DeterministicModel"
        assert config["environment_type"] == "minisweagent.environments.local.LocalEnvironment"

        assert saved_data["info"]["exit_status"] == "Submitted"
        assert saved_data["info"]["submission"] == "test result"
        assert saved_data["trajectory_format"] == "mini-swe-agent-1.1"


def test_agent_serialize():
    """Test that agent.serialize returns the correct structure."""
    config_path = Path("src/minisweagent/config/default.yaml")
    with open(config_path) as f:
        default_config = yaml.safe_load(f)["agent"]

    model = DeterministicModel(outputs=[make_output("echo 'test'", [])])
    env = LocalEnvironment()
    agent = DefaultAgent(model, env, **default_config)

    agent.add_messages({"role": "system", "content": "test system message"})
    agent.add_messages({"role": "user", "content": "test user message"})

    data = agent.serialize()

    assert "info" in data
    assert "config" in data["info"]
    assert "messages" in data
