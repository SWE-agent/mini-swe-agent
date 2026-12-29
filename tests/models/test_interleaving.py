import pytest

from minisweagent.models.extra.roulette import InterleavingModel
from minisweagent.models.test_models import make_output


@pytest.mark.parametrize(("sequence", "expected"), [(None, "aba"), ([1, 1, 0], "bba")])
def test_text_queries_share_the_interleaving_sequence(reset_global_stats, sequence, expected):
    model = InterleavingModel(
        model_kwargs=[
            {
                "model_class": "deterministic",
                "model_name": name,
                "outputs": [make_output(name, [])],
                "query_text_output": name,
            }
            for name in "ab"
        ],
        sequence=sequence,
    )

    assert model.query_text([])["content"] == expected[0]
    assert model.query_text([])["content"] == expected[1]
    assert model.query([])["model_name"] == expected[2]
