"""Scheduler: cost avoided, top-K ranking, knapsack and survival-to-class conversion."""
import numpy as np

from src.schedule import cost_avoided, knapsack, plan_outcome, top_k
from src.survival import proba_from_survival


def test_cost_avoided_orders_by_risk() -> None:
    healthy = [1.0, 0, 0, 0, 0]
    risky = [0.5, 0, 0, 0, 0.5]
    a = cost_avoided(np.array([healthy, risky]))
    assert a[0] < 0 < a[1]          # servicing a healthy truck only costs the false alarm
    assert np.isclose(a[0], -7.0)   # cheapest urgent prediction for a sure class 0 is class 1 (7)


def test_top_k_is_stable() -> None:
    assert top_k(np.array([1.0, 3.0, 3.0, 2.0]), 2).tolist() == [1, 2]


def test_knapsack_respects_hours_and_beats_greedy() -> None:
    value = np.array([10.0, 6.0, 6.0, -1.0])
    hours = np.array([10.0, 5.0, 5.0, 1.0])
    chosen = knapsack(value, hours, capacity_hours=10)
    assert hours[chosen].sum() <= 10
    assert sorted(chosen.tolist()) == [1, 2]   # 12 beats the single best truck (10)


def test_knapsack_equal_hours_equals_top_k() -> None:
    rng = np.random.default_rng(0)
    value = rng.uniform(1, 100, size=30)
    chosen = knapsack(value, np.ones(30), capacity_hours=5)
    assert sorted(chosen.tolist()) == sorted(top_k(value, 5).tolist())


def test_plan_outcome_counts() -> None:
    y = np.array([0, 4, 2, 0])
    out = plan_outcome(y, np.array([1, 3]))
    assert out["caught_1to4"] == 1 and out["caught_c4"] == 1
    assert out["fleet_cost"] == 0 + 0 + 300 + 10   # class 2 missed (300), false alarm on truck 3 (10)


def test_proba_from_survival() -> None:
    times = np.array([3.0, 10.0, 20.0, 40.0, 60.0])
    surv = np.array([[0.95, 0.9, 0.8, 0.7, 0.6]])
    p = proba_from_survival(surv, times)[0]
    # S(6)=0.95, S(12)=0.9, S(24)=0.8, S(48)=0.7
    assert np.allclose(p, [0.7, 0.1, 0.1, 0.05, 0.05])
    assert np.isclose(p.sum(), 1.0)


def test_plan_fleet_skips_unprofitable_and_respects_hours() -> None:
    from src.evaluate import cost_matrix
    from src.schedule import plan_fleet
    rng = np.random.default_rng(0)
    proba = rng.dirichlet([30, 1, 1, 1, 1], size=300)
    m = cost_matrix(60)
    by_k = plan_fleet(proba, m, k=250)
    assert (by_k["cost_avoided"][by_k["chosen"]] > 0).all()
    assert len(by_k["chosen"]) <= 250
    by_h = plan_fleet(proba, m, capacity_hours=100, hours_early=4, hours_late=8)
    assert by_h["hours"][by_h["chosen"]].sum() <= 100
    assert (by_h["cost_avoided"][by_h["chosen"]] > 0).all()
