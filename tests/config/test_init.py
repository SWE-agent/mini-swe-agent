"""Tests for minisweagent.config.__init__."""

import os
import subprocess
import sys

import pytest
from litellm import ModelResponse

from minisweagent.config import (
    _key_value_spec_to_nested_dict,
    builtin_config_dir,
    get_config_from_spec,
    get_config_path,
)
from minisweagent.models import get_model, get_model_class
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
from minisweagent.models.openrouter_textbased_model import OpenRouterTextbasedModel
from minisweagent.models.portkey_model import PortkeyModel


class TestKeyValueSpecToNestedDict:
    """Tests for _key_value_spec_to_nested_dict function."""

    def test_simple_string_value(self):
        assert _key_value_spec_to_nested_dict("key=value") == {"key": "value"}

    def test_simple_string_with_quotes(self):
        assert _key_value_spec_to_nested_dict('key="value"') == {"key": "value"}

    def test_nested_single_level(self):
        assert _key_value_spec_to_nested_dict("agent.mode=yolo") == {"agent": {"mode": "yolo"}}

    def test_nested_multiple_levels(self):
        assert _key_value_spec_to_nested_dict("a.b.c=value") == {"a": {"b": {"c": "value"}}}

    def test_deeply_nested(self):
        assert _key_value_spec_to_nested_dict("a.b.c.d.e=value") == {"a": {"b": {"c": {"d": {"e": "value"}}}}}

    def test_integer_value(self):
        assert _key_value_spec_to_nested_dict("count=42") == {"count": 42}

    def test_negative_integer(self):
        assert _key_value_spec_to_nested_dict("value=-10") == {"value": -10}

    def test_float_value(self):
        assert _key_value_spec_to_nested_dict("temperature=0.7") == {"temperature": 0.7}

    def test_negative_float(self):
        assert _key_value_spec_to_nested_dict("value=-3.14") == {"value": -3.14}

    def test_boolean_true(self):
        assert _key_value_spec_to_nested_dict("enabled=true") == {"enabled": True}

    def test_boolean_false(self):
        assert _key_value_spec_to_nested_dict("enabled=false") == {"enabled": False}

    def test_null_value(self):
        assert _key_value_spec_to_nested_dict("value=null") == {"value": None}

    def test_list_value(self):
        assert _key_value_spec_to_nested_dict('tags=["a","b","c"]') == {"tags": ["a", "b", "c"]}

    def test_list_of_numbers(self):
        assert _key_value_spec_to_nested_dict("numbers=[1,2,3]") == {"numbers": [1, 2, 3]}

    def test_dict_value(self):
        assert _key_value_spec_to_nested_dict('config={"key":"value"}') == {"config": {"key": "value"}}

    def test_nested_with_integer(self):
        assert _key_value_spec_to_nested_dict("model.max_tokens=1000") == {"model": {"max_tokens": 1000}}

    def test_nested_with_float(self):
        assert _key_value_spec_to_nested_dict("model.temperature=0.5") == {"model": {"temperature": 0.5}}

    def test_nested_with_boolean(self):
        assert _key_value_spec_to_nested_dict("agent.verbose=true") == {"agent": {"verbose": True}}

    def test_model_name_example(self):
        result = _key_value_spec_to_nested_dict("model.model_name=anthropic/claude-sonnet-4-5-20250929")
        assert result == {"model": {"model_name": "anthropic/claude-sonnet-4-5-20250929"}}

    def test_empty_string_value(self):
        assert _key_value_spec_to_nested_dict('key=""') == {"key": ""}

    def test_value_with_spaces(self):
        assert _key_value_spec_to_nested_dict('message="hello world"') == {"message": "hello world"}

    def test_zero_integer(self):
        assert _key_value_spec_to_nested_dict("value=0") == {"value": 0}

    def test_zero_float(self):
        assert _key_value_spec_to_nested_dict("value=0.0") == {"value": 0.0}

    @pytest.mark.parametrize("config_spec", ["=value", "model..name=value", "model.=value"])
    def test_empty_key_raises_value_error(self, config_spec):
        with pytest.raises(ValueError, match="empty config key"):
            _key_value_spec_to_nested_dict(config_spec)


class TestGetConfigFromSpec:
    """Tests for get_config_from_spec function."""

    def test_uses_key_value_spec_for_equals_sign(self):
        result = get_config_from_spec("agent.mode=yolo")
        assert result == {"agent": {"mode": "yolo"}}

    def test_uses_key_value_spec_with_number(self):
        result = get_config_from_spec("model.max_tokens=500")
        assert result == {"model": {"max_tokens": 500}}

    def test_search_skips_directories(self, tmp_path):
        (tmp_path / "mini.yaml").mkdir()
        config_dir = tmp_path / "configs"
        config_dir.mkdir()
        (config_dir / "mini.yaml").write_text("key: custom", encoding="utf-8")
        code = (
            "from minisweagent.config import get_config_from_spec, get_config_path, builtin_config_dir\n"
            "from pathlib import Path\n"
            "import pytest\n"
            "assert get_config_from_spec('mini') == {'key': 'custom'}\n"
            f"path = Path({str(config_dir / 'mini.yaml')!r})\n"
            "path.unlink(); path.mkdir()\n"
            "assert get_config_path('mini') == builtin_config_dir / 'mini.yaml'\n"
            "with pytest.raises(FileNotFoundError):\n"
            "    get_config_path(path)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=tmp_path,
            env={**os.environ, "MSWEA_CONFIG_DIR": str(config_dir)},
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    def test_loads_yaml_file_when_no_equals(self, tmp_path):
        config_file = tmp_path / "test.yaml"
        config_file.write_text("key: value\nnumber: 42")
        result = get_config_from_spec(config_file)
        assert result == {"key": "value", "number": 42}

    def test_loads_utf8_yaml_regardless_of_locale(self, tmp_path):
        # subprocess under a C/ascii locale: read_text() with no encoding= would crash or garble a UTF-8 config
        config_file = tmp_path / "unicode.yaml"
        config_file.write_text("system_template: a — b", encoding="utf-8")
        env = {
            **os.environ,
            "LC_ALL": "C",
            "LANG": "C",
            "PYTHONUTF8": "0",
            "PYTHONCOERCECLOCALE": "0",
            "MSWEA_SILENT_STARTUP": "1",
        }
        code = (
            "from minisweagent.config import get_config_from_spec; "
            f"assert len(get_config_from_spec(r'{config_file}')['system_template']) == 5"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        assert result.returncode == 0, result.stderr


_ALL_BUILTIN_CONFIGS = list(builtin_config_dir.rglob("*.yaml"))


@pytest.mark.parametrize("yaml_file", _ALL_BUILTIN_CONFIGS, ids=[f.stem for f in _ALL_BUILTIN_CONFIGS])
def test_all_builtin_configs_findable_by_name(yaml_file):
    """All builtin YAML configs should be findable by their stem name."""
    assert get_config_path(yaml_file.stem) == yaml_file


@pytest.mark.parametrize(
    ("preset", "expected_class"),
    [
        ("mini_textbased", LitellmTextbasedModel),
        ("swebench_backticks", LitellmTextbasedModel),
        ("swebench_xml", OpenRouterTextbasedModel),
    ],
)
def test_text_preset_parses_example(preset: str, expected_class: type):
    config = get_config_from_spec(preset)
    model = get_model("test", config["model"])
    example = config["agent"]["instance_template"].split("<example_response>")[1].split("</example_response>")[0]
    response = ModelResponse(choices=[{"message": {"content": example}}])
    assert model._parse_actions(response) == [{"command": "ls -la"}]
    assert type(model) is expected_class


@pytest.mark.parametrize(
    ("preset", "expected_class"),
    [
        ("mini", LitellmModel),
        ("swebench", LitellmModel),
        ("programbench", LitellmModel),
        ("swebench_modal", PortkeyModel),
    ],
)
def test_tool_call_preset_model(preset: str, expected_class: type):
    config = get_config_from_spec(preset)["model"]
    assert get_model_class("test", config.get("model_class", "")) is expected_class
