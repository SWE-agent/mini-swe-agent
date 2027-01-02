import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest

from minisweagent.agents import get_agent_class
from minisweagent.context import get_context_class
from minisweagent.environments import get_environment_class
from minisweagent.models import get_model_class


@pytest.fixture(params=[get_agent_class, get_context_class, get_environment_class, partial(get_model_class, "")])
def resolve(request: pytest.FixtureRequest) -> Callable[[str], type]:
    return request.param


@pytest.mark.parametrize(
    ("source", "error", "detail"),
    [
        ("import mswea_missing_dependency", ModuleNotFoundError, "mswea_missing_dependency"),
        ("from pathlib import MissingExport", ImportError, "MissingExport"),
        ("int('invalid-setting')", ValueError, "invalid-setting"),
        ("import pathlib; pathlib.MissingExport", AttributeError, "MissingExport"),
    ],
)
def test_component_import_failures(
    resolve: Callable[[str], type], tmp_path: Path, source: str, error: type[Exception], detail: str
) -> None:
    (tmp_path / "mswea_custom_component.py").write_text(source + "\nclass Custom: pass\n")
    sys.path.insert(0, str(tmp_path))
    try:
        with pytest.raises(error, match=detail):
            resolve("mswea_custom_component.Custom")
    finally:
        sys.path.remove(str(tmp_path))


def test_unknown_component(resolve: Callable[[str], type]) -> None:
    for spec in ("unknown", "missing_package.plugin.Custom", "pathlib.MissingExport"):
        with pytest.raises(ValueError, match="Unknown .*available:"):
            resolve(spec)


@pytest.mark.parametrize(
    ("loader", "alias"),
    [
        (get_agent_class, "default"),
        (get_context_class, "full"),
        (get_environment_class, "local"),
        (partial(get_model_class, ""), "deterministic"),
    ],
)
def test_aliases_and_explicit_paths(loader: Callable[[str], type], alias: str) -> None:
    cls = loader(alias)
    assert loader(f"{cls.__module__}.{cls.__name__}") is cls
