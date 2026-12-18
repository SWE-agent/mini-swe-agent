import pytest
from pydantic import ValidationError

from minisweagent.models import GLOBAL_MODEL_STATS
from minisweagent.models.extra.roulette import (
    InterleavingModel,
    InterleavingModelConfig,
    RouletteModel,
    RouletteModelConfig,
)
from minisweagent.models.test_models import DeterministicModel, make_output


def model_kwargs() -> list[dict]:
    return [
        {
            "model_class": "deterministic",
            "model_name": name,
            "outputs": [make_output(name, []) for _ in range(6)],
            "cost_per_call": 0.25,
        }
        for name in ["first", "second"]
    ]


@pytest.mark.parametrize(
    ("config_class", "model_class"),
    [(RouletteModelConfig, RouletteModel), (InterleavingModelConfig, InterleavingModel)],
)
def test_empty_model_lists_are_rejected_before_queries(config_class, model_class, reset_global_stats):
    with pytest.raises(ValidationError, match="model_kwargs"):
        config_class(model_kwargs=[])
    with pytest.raises(ValidationError, match="model_kwargs"):
        model_class(model_kwargs=[])
    assert GLOBAL_MODEL_STATS.n_calls == 0
    assert GLOBAL_MODEL_STATS.cost == 0


@pytest.mark.parametrize(
    ("sequence", "error"),
    [
        ([], "at least 1 item"),
        ([0, 1, 2], "sequence index 2 is out of range"),
        ([0, 1, -3], "sequence index -3 is out of range"),
    ],
)
def test_invalid_sequences_are_rejected_before_queries(sequence, error, reset_global_stats):
    with pytest.raises(ValidationError, match=error):
        InterleavingModelConfig(model_kwargs=model_kwargs(), sequence=sequence)
    with pytest.raises(ValidationError, match=error):
        InterleavingModel(model_kwargs=model_kwargs(), sequence=sequence)
    assert GLOBAL_MODEL_STATS.n_calls == 0
    assert GLOBAL_MODEL_STATS.cost == 0


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        (None, ["first", "second"] * 3),
        ([0, 0, 1], ["first", "first", "second"] * 2),
        ([-2, -1, -1], ["first", "second", "second"] * 2),
        ([-1], ["second"] * 6),
        ([0], ["first"] * 6),
    ],
)
def test_valid_sequences_preserve_routing_and_costs(sequence, expected, reset_global_stats):
    model = InterleavingModel(model_kwargs=model_kwargs(), sequence=sequence)

    assert all(isinstance(child, DeterministicModel) for child in model.models)
    assert [model.query([])["content"] for _ in range(6)] == expected
    assert model.config.sequence == sequence
    assert GLOBAL_MODEL_STATS.n_calls == 6
    assert GLOBAL_MODEL_STATS.cost == 1.5


def test_roulette_can_use_one_child(reset_global_stats):
    model = RouletteModel(model_kwargs=model_kwargs()[:1])

    assert isinstance(model.select_model(), DeterministicModel)
    assert [model.query([])["content"] for _ in range(6)] == ["first"] * 6
    assert GLOBAL_MODEL_STATS.n_calls == 6
    assert GLOBAL_MODEL_STATS.cost == 1.5
