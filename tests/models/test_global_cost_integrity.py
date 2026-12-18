import pytest

from minisweagent.models import GlobalModelStats


@pytest.mark.parametrize("cost", [float("nan"), float("inf"), float("-inf"), -0.5])
def test_invalid_cost_does_not_corrupt_budget(cost):
    stats = GlobalModelStats()
    stats.cost_limit = 1.0
    stats.call_limit = 0
    stats.add(0.25)

    with pytest.raises(ValueError, match="finite.*non-negative"):
        stats.add(cost)

    assert stats.cost == 0.25
    assert stats.n_calls == 1
    with pytest.raises(RuntimeError, match="limit exceeded"):
        stats.add(1.0)


def test_free_calls_still_count_toward_call_limit():
    stats = GlobalModelStats()
    stats.cost_limit = 0
    stats.call_limit = 2
    stats.add(0.0)
    with pytest.raises(RuntimeError, match="limit exceeded"):
        stats.add(0.0)
    assert stats.cost == 0.0
    assert stats.n_calls == 2
