"""Cost matrix, cost-based prediction and the metrics every model must report.

Rows of COST are the actual class, columns the predicted class (see context.md).
The costs are assumptions for this project, not Scania figures.
"""
import numpy as np
import pandas as pd

COST: np.ndarray = np.array(
    [
        [0, 7, 8, 9, 10],
        [200, 0, 7, 8, 9],
        [300, 200, 0, 7, 8],
        [400, 300, 200, 0, 7],
        [500, 400, 300, 200, 0],
    ],
    dtype=float,
)
N_CLASSES: int = COST.shape[0]


def cost_matrix(false_alarm: float = 7.0) -> np.ndarray:
    """The cost matrix with a different price for servicing a healthy truck (actual class 0).

    Row 0 becomes false_alarm, +1, +2, +3 for predicted classes 1-4 (the base matrix is 7, 8, 9, 10).
    All other cells are unchanged. cost_matrix(7) == COST.
    """
    m = COST.copy()
    m[0, 1:] = false_alarm + np.arange(N_CLASSES - 1)
    return m


def expected_cost(proba: np.ndarray) -> np.ndarray:
    """Expected cost of each possible prediction: (n, 5) probabilities -> (n, 5) costs.

    expected_cost[i, j] = sum over actual k of P(actual = k) * COST[k, j]
    """
    return np.asarray(proba, dtype=float) @ COST


def predict_min_cost(proba: np.ndarray) -> np.ndarray:
    """Pick, for each row, the class whose expected cost is lowest."""
    return expected_cost(proba).argmin(axis=1)


def scale_risk(proba: np.ndarray, factor: float) -> np.ndarray:
    """Multiply the probabilities of classes 1-4 by `factor`, then renormalise rows to sum to 1.

    factor < 1 makes the model less alarmed. Used to correct a known shift in the
    failure rate between training and scoring data; the factor is chosen on validation.
    """
    p = np.asarray(proba, dtype=float).copy()
    p[:, 1:] *= factor
    return p / p.sum(axis=1, keepdims=True)


def total_cost(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Sum of COST[actual, predicted] over all rows."""
    return float(COST[np.asarray(y_true, int), np.asarray(y_pred, int)].sum())


def cost_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Total cost, recall of classes 1-4, false alarms and per-class recall.

    - recall_1to4: share of vehicles in classes 1-4 that were flagged (predicted anything but 0)
    - false_alarms: vehicles in class 0 that were flagged
    - recall_c{k}: share of class k predicted exactly as k
    """
    y_true = np.asarray(y_true, int)
    y_pred = np.asarray(y_pred, int)
    at_risk = y_true > 0
    report: dict[str, float] = {
        "total_cost": total_cost(y_true, y_pred),
        "recall_1to4": float((y_pred[at_risk] > 0).mean()) if at_risk.any() else float("nan"),
        "caught_1to4": int((y_pred[at_risk] > 0).sum()),
        "n_1to4": int(at_risk.sum()),
        "false_alarms": int(((y_true == 0) & (y_pred > 0)).sum()),
        "accuracy": float((y_true == y_pred).mean()),
    }
    for k in range(1, N_CLASSES):
        mask = y_true == k
        report[f"recall_c{k}"] = float((y_pred[mask] == k).mean()) if mask.any() else float("nan")
    return report


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Confusion matrix as a labelled DataFrame (rows actual, columns predicted)."""
    m = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    np.add.at(m, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)
    idx = [f"actual_{k}" for k in range(N_CLASSES)]
    cols = [f"pred_{k}" for k in range(N_CLASSES)]
    return pd.DataFrame(m, index=idx, columns=cols)
