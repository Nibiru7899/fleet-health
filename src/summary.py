"""Evidence summary for the web app: real numbers only, read from files the pipeline wrote.

- Test results: parsed from reports/test_result.md (written once by src/final_test.py).
- Validation curve: for every K, how many trucks in the champion's top K actually failed
  (validation labels), and what random choice would catch on average.

Run from the project root:  python -m src.summary   (writes data/processed/summary.json)
"""
import json
import re

import pandas as pd

from src.config import PROCESSED_DIR, ROOT
from src.predict import FLEET_PATH

SUMMARY_PATH = PROCESSED_DIR / "summary.json"
TEST_REPORT = ROOT / "reports" / "test_result.md"
MAX_K = 500


def _md_tables(text: str) -> list[list[dict[str, str]]]:
    """All markdown tables in a document, as lists of row dicts."""
    tables, block = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            block.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif block:
            head, rows = block[0], [r for r in block[2:]]
            tables.append([dict(zip(head, r)) for r in rows])
            block = []
    return tables


def _num(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


def test_results() -> dict:
    """Model rows and K rows from the one-time test report."""
    text = TEST_REPORT.read_text(encoding="utf-8")
    models, k_rows = _md_tables(text)[:2]
    head = re.search(r"Test set: ([\d,]+) vehicles, (\d+) in classes 1-4 \((\d+) in class 4\)", text)
    return {
        "vehicles": int(head.group(1).replace(",", "")),
        "failing": int(head.group(2)),
        "class4": int(head.group(3)),
        "models": [{"model": r["model"], "total_cost": _num(r["total_cost"]), "recall_1to4": _num(r["recall_1to4"]),
                    "caught_1to4": _num(r["caught_1to4"]), "false_alarms": _num(r["false_alarms"])} for r in models],
        "by_k": [{"k": int(r["K"]), "method": r["method"], "caught_1to4": _num(r["caught_1to4"]),
                   "fleet_cost": _num(r["fleet_cost"])} for r in k_rows],
    }


def validation_curve() -> dict:
    """Failures caught in the champion's top K on the (simulated) fleet, K = 1..MAX_K."""
    fleet = pd.read_parquet(FLEET_PATH)  # already sorted by cost avoided, champion-scored
    labels = pd.read_parquet(PROCESSED_DIR / "validation_labels.parquet").set_index("vehicle_id")["class_label"]
    failed = (labels.loc[fleet["vehicle_id"]].to_numpy() > 0).astype(int)
    caught = failed.cumsum()[:MAX_K].tolist()
    n, n_fail = len(failed), int(failed.sum())
    return {
        "vehicles": n,
        "failing": n_fail,
        "model": fleet["model"].iloc[0],
        "caught_by_k": caught,                                   # index i -> K = i + 1
        "random_by_k": [round((k + 1) * n_fail / n, 2) for k in range(MAX_K)],
    }


def build_summary() -> dict:
    """Everything the evidence section shows."""
    return {"test": test_results(), "validation": validation_curve(),
            "notes": {"fleet": "validation vehicles at their last readout (simulated fleet)",
                      "costs": "cost matrix, K and job hours are assumptions, not Scania figures"}}


def write_summary() -> dict:
    """Write summary.json for the UI's evidence section."""
    s = build_summary()
    SUMMARY_PATH.write_text(json.dumps(s, indent=1), encoding="utf-8")
    return s


if __name__ == "__main__":
    s = write_summary()
    v = s["validation"]
    print(f"wrote {SUMMARY_PATH}: test models {len(s['test']['models'])}, "
          f"validation caught at K=100: {v['caught_by_k'][99]} of {v['failing']}")
