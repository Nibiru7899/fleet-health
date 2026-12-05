"""How much do the results depend on the assumed cost of a false alarm?

The champion's validation probabilities stay fixed (risk factor 0.819 included, chosen under the base
costs). Only the price of servicing a healthy truck changes: 7 (the base matrix), 25, 50, 100, 200.
For each price we redo the decisions with that matrix and score them with that same matrix.
Validation only: the test set is not used.

Run from the project root:  python -m src.sensitivity
Writes reports/cost_sensitivity.md and data/processed/cost_sensitivity.json.
"""
import json

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, ROOT
from src.evaluate import N_CLASSES, cost_matrix
from src.predict import FLEET_PATH
from src.schedule import K_VALUES, top_k
from src.train import markdown_table

FALSE_ALARM_PRICES: tuple[float, ...] = (7.0, 25.0, 50.0, 100.0, 200.0)
REPORT = ROOT / "reports" / "cost_sensitivity.md"
OUT_JSON = PROCESSED_DIR / "cost_sensitivity.json"


def break_even_risk(false_alarm: float) -> float:
    """Failure risk above which servicing beats leaving, for a truck that would fail within 6 steps.

    Leave:   p * 500          Service as class 4:   (1 - p) * (false_alarm + 3)
    """
    fa4 = false_alarm + 3
    return fa4 / (500 + fa4)


def scenario(proba: np.ndarray, y: np.ndarray, false_alarm: float) -> dict:
    """Decisions and outcomes on validation when a false alarm costs `false_alarm`."""
    m = cost_matrix(false_alarm)
    ec = proba @ m
    pred = ec.argmin(axis=1)
    avoided = ec[:, 0] - ec[:, 1:].min(axis=1)
    act = ec[:, 1:].argmin(axis=1) + 1
    floor = float(m[y, 0].sum())
    total = float(m[y, pred].sum())
    at_risk = y > 0
    row = {
        "false_alarm_cost": false_alarm,
        "break_even_risk_pct": round(100 * break_even_risk(false_alarm), 1),
        "floor_cost": floor,
        "total_cost": total,
        "saving_pct": round(100 * (1 - total / floor), 1),
        "flagged": int((pred > 0).sum()),
        "recall_1to4_pct": round(100 * float((pred[at_risk] > 0).mean()), 1),
        "false_alarms": int(((y == 0) & (pred > 0)).sum()),
    }
    for k in K_VALUES:
        chosen = top_k(avoided, k)
        chosen = chosen[avoided[chosen] > 0]   # never service a truck that is expected to cost more than it saves
        plan = np.zeros_like(y)
        plan[chosen] = act[chosen]
        row[f"serviced_at_{k}"] = int(len(chosen))
        row[f"caught_at_{k}"] = int(at_risk[chosen].sum())
        row[f"saving_at_{k}_pct"] = round(100 * (1 - float(m[y, plan].sum()) / floor), 1)
    return row


def run() -> pd.DataFrame:
    """All scenarios on the champion's validation probabilities."""
    fleet = pd.read_parquet(FLEET_PATH)
    labels = pd.read_parquet(PROCESSED_DIR / "validation_labels.parquet").set_index("vehicle_id")["class_label"]
    proba = fleet[[f"p{k}" for k in range(N_CLASSES)]].to_numpy()
    y = labels.loc[fleet["vehicle_id"]].to_numpy().astype(int)
    return pd.DataFrame([scenario(proba, y, f) for f in FALSE_ALARM_PRICES]).assign(model=fleet["model"].iloc[0])


def main() -> None:
    table = run()
    show = table.drop(columns="model").copy()
    for c in ("false_alarm_cost", "floor_cost", "total_cost"):
        show[c] = show[c].astype(int)
    text = "\n".join([
        "# Cost sensitivity (validation)",
        "",
        f"Model: {table['model'].iloc[0]} (champion), probabilities fixed, risk factor chosen under the base costs. "
        f"Validation: {len(pd.read_parquet(FLEET_PATH)):,} vehicles. Only the cost of servicing a healthy truck changes "
        "(row 0 of the matrix becomes F, F+1, F+2, F+3); misses still cost 200-500. Each scenario is decided and "
        "scored with its own matrix. Costs are assumptions.",
        "",
        markdown_table(show),
        "",
        "break_even_risk_pct: failure risk above which servicing a truck that would fail within 6 steps pays off.",
        "saving_pct: total cost below doing nothing when every flagged truck is serviced. At capacity K the workshop "
        "takes the top K but skips trucks whose expected cost avoided is negative (serviced_at_K).",
        "",
    ])
    REPORT.write_text(text, encoding="utf-8")
    OUT_JSON.write_text(table.to_json(orient="records", indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
