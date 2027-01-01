from concurrent.futures import ThreadPoolExecutor

import pytest

from evaltutor.budget import LIMIT, PRICES, Blocked, Budget, checks, configured_limit


@pytest.fixture
def budget(tmp_path, monkeypatch):
    monkeypatch.setenv("EVALTUTOR_LIVE", "1")
    monkeypatch.setenv("EVALTUTOR_MAX_COST_USD", "1.00")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-fixture")
    return Budget(tmp_path / "budget.db", cap=LIMIT)


@pytest.mark.parametrize(
    "key,value",
    [
        ("OPENAI_API_KEY", "   "),
        ("EVALTUTOR_LIVE", "true"),
        ("EVALTUTOR_MAX_COST_USD", "0"),
        ("EVALTUTOR_MAX_COST_USD", "-1"),
        ("EVALTUTOR_MAX_COST_USD", "NaN"),
    ],
)
def test_live_environment_is_required(key, value, monkeypatch, budget):
    assert all(checks().values())
    monkeypatch.setenv(key, value)
    with pytest.raises(Blocked):
        budget.reserve("a", 1)
    assert not budget.path.exists()


def test_integer_costs():
    assert PRICES["gpt-5.4-mini"].cost(100, 2) == 84_000
    assert PRICES["text-embedding-3-small"].cost(1) == 20
    for bad in (-1, 0.5, True, "1"):
        with pytest.raises(ValueError):
            PRICES["gpt-5.4-mini"].cost(bad)
    with pytest.raises(ValueError):
        PRICES["text-embedding-3-small"].cost(1, 1)


def test_pending_holds_and_settled_cost_survive_restart(budget):
    budget.reserve("a", LIMIT)
    other = Budget(budget.path, cap=LIMIT)
    with pytest.raises(Blocked):
        other.reserve("b", 1)
    other.settle("a", 10)
    with pytest.raises(Blocked):
        budget.reserve("a", 1)
    with pytest.raises(Blocked):
        budget.reserve("b", LIMIT - 9)
    budget.reserve("b", LIMIT - 10)
    with pytest.raises(Blocked):
        other.reserve("c", 1)


def test_invalid_amounts_and_repeat_settlement(budget):
    for bad in (0, -1, 1.5, True, LIMIT + 1):
        with pytest.raises(Blocked):
            budget.reserve("a", bad)
    budget.reserve("a", 100)
    for bad in (101, -1, 1.5, True):
        with pytest.raises(Blocked):
            budget.settle("a", bad)
    budget.settle("a", 1)
    with pytest.raises(Blocked):
        budget.settle("a", 0)


def test_concurrent_reservations_share_one_cap(budget):
    def reserve(i):
        try:
            Budget(budget.path, cap=LIMIT).reserve(str(i), LIMIT // 2 + 1)
        except Blocked:
            return False
        return True

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(pool.map(reserve, range(12))) == 1


def test_lower_environment_limit_and_absolute_ceiling(budget, monkeypatch):
    monkeypatch.setenv("EVALTUTOR_MAX_COST_USD", "100")
    assert configured_limit() == LIMIT
    with pytest.raises(Blocked):
        Budget(budget.path).reserve("a", 600_000_000)
    monkeypatch.setenv("EVALTUTOR_MAX_COST_USD", "0.03")
    assert configured_limit() == 30_000_000
    with pytest.raises(Blocked):
        budget.reserve("a", 30_000_001)


def test_cache_and_settlement_are_atomic(budget):
    budget.reserve("a", 100)
    with pytest.raises(ValueError):
        budget.settle("a", 3, {"good": 1, "bad": float("nan")})
    assert budget.totals() == (0, 100)
    assert budget.lookup("good") is None
