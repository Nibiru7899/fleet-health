"""Cost matrix, lowest-expected-cost prediction and metrics."""
import numpy as np

from src.evaluate import COST, cost_report, expected_cost, predict_min_cost, total_cost


def test_cost_matrix_shape_and_diagonal() -> None:
    assert COST.shape == (5, 5)
    assert (np.diag(COST) == 0).all()
    assert COST[4, 0] == 500 and COST[0, 4] == 10


def test_sure_probabilities_pick_that_class() -> None:
    proba = np.eye(5)
    assert predict_min_cost(proba).tolist() == [0, 1, 2, 3, 4]


def test_small_failure_risk_already_flags() -> None:
    """Missing class 4 costs 500 but a false alarm costs at most 10, so ~2% risk is enough."""
    p = np.array([[0.98, 0, 0, 0, 0.02]])
    # predict 0: 0.02*500 = 10 ; predict 4: 0.98*10 = 9.8 -> 4 is cheaper
    assert np.allclose(expected_cost(p)[0, [0, 4]], [10.0, 9.8])
    assert predict_min_cost(p)[0] == 4
    assert predict_min_cost(np.array([[0.99, 0, 0, 0, 0.01]]))[0] == 0


def test_total_cost_and_report() -> None:
    y_true = np.array([0, 0, 1, 4, 4])
    y_pred = np.array([0, 3, 0, 4, 2])
    assert total_cost(y_true, y_pred) == 0 + 9 + 200 + 0 + 300
    r = cost_report(y_true, y_pred)
    assert r["false_alarms"] == 1
    assert r["caught_1to4"] == 2 and r["n_1to4"] == 3
    assert np.isclose(r["recall_c4"], 0.5)


def test_scale_risk() -> None:
    from src.evaluate import scale_risk
    p = np.array([[0.9, 0.05, 0.0, 0.0, 0.05]])
    assert np.allclose(scale_risk(p, 1.0), p)
    q = scale_risk(p, 0.5)
    assert np.isclose(q.sum(), 1.0) and q[0, 0] > p[0, 0]
    assert np.isclose(q[0, 1] / q[0, 4], 1.0)  # ratios among classes 1-4 unchanged


def test_cost_matrix_base_and_false_alarm_row() -> None:
    from src.evaluate import COST, cost_matrix
    assert (cost_matrix(7) == COST).all()
    m = cost_matrix(50)
    assert list(m[0]) == [0, 50, 51, 52, 53]
    assert (m[1:] == COST[1:]).all()          # misses and early service unchanged


def test_break_even_risk() -> None:
    from src.sensitivity import break_even_risk
    p = break_even_risk(7)
    assert abs(p * 500 - (1 - p) * 10) < 1e-9  # leaving and servicing cost the same at break-even


def test_cost_matrix_breakdown_scales_only_late_cells() -> None:
    from src.evaluate import COST, cost_matrix
    m = cost_matrix(7, 1000)
    assert m[4, 0] == 1000 and m[1, 0] == 400 and m[3, 1] == 600   # too late: doubled
    assert m[1, 2] == COST[1, 2] and m[0, 1] == 7                  # early action and false alarm unchanged


def test_break_even_risk_general() -> None:
    from src.evaluate import break_even_risk
    p = break_even_risk(50, 2000)
    assert abs(p * 2000 - (1 - p) * 53) < 1e-9
