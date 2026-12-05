"""Part 5: score the test set ONCE with the decisions fixed on validation.

Everything is frozen before this runs: champion and challenger (registry aliases), their risk
factors (chosen on validation) and K. The script refuses to run again if the result exists,
so the test set cannot be used to make choices.

Run from the project root:  python -m src.final_test
"""
import os
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import shutil
import tempfile
from datetime import date
from pathlib import Path

import duckdb
import mlflow
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, ROOT
from src.evaluate import cost_report
from src.predict import load_model, score
from src.registry import CHALLENGER, CHAMPION, MODEL_NAME, client
from src.schedule import K_VALUES, plan_outcome, top_k
from src.train import markdown_table

RESULT = ROOT / "reports" / "test_result.md"
P = PROCESSED_DIR.as_posix()


def load_alias(c, alias: str) -> tuple[dict, str]:
    """Download the model file behind a registry alias."""
    mv = c.get_model_version_by_alias(MODEL_NAME, alias)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(artifact_uri=mv.source, dst_path=tmp))
        f = next(local.glob("*.joblib"))
        keep = Path(tmp).parent / f"final_{alias}.joblib"
        shutil.copyfile(f, keep)
    saved = load_model(keep)
    saved["name"] = f"{mv.tags.get('file', '').removesuffix('.joblib')} (v{mv.version}, {alias})"
    return saved, str(mv.version)


def main() -> None:
    if RESULT.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{RESULT} exists: the test set has already been scored once.")
    c = client()
    readouts = duckdb.sql(f"SELECT * FROM '{P}/test_operational_readouts.parquet'").df()
    specs = duckdb.sql(f"SELECT * FROM '{P}/test_specifications.parquet'").df()
    labels = duckdb.sql(f"SELECT * FROM '{P}/test_labels.parquet'").df()
    y_all = labels.set_index("vehicle_id")["class_label"]

    rows, k_rows = [], []
    y = None
    for alias in (CHAMPION, CHALLENGER):
        saved, _ = load_alias(c, alias)
        scored = score(saved, readouts, specs)
        y = y_all.loc[scored["vehicle_id"]].to_numpy()
        rows.append({"model": saved["name"], "risk_factor": saved.get("risk_factor", 1.0),
                     **cost_report(y, scored["predicted_class"].to_numpy())})
        for k in K_VALUES:
            chosen = top_k(scored["cost_avoided"].to_numpy(), k)
            k_rows.append({"K": k, "method": saved["name"],
                           **plan_outcome(y, chosen, scored["service_class"].to_numpy())})
    rows.insert(0, {"model": "floor (always 0)", "risk_factor": np.nan, **cost_report(y, np.zeros_like(y))})
    rng = np.random.default_rng(42)
    for k in K_VALUES:
        rand = [plan_outcome(y, rng.choice(len(y), size=k, replace=False)) for _ in range(200)]
        k_rows.append({"K": k, "method": "random (mean of 200)",
                       **{m: float(np.mean([r[m] for r in rand])) for m in rand[0]}})

    table = pd.DataFrame(rows)
    for col in ("recall_1to4", "accuracy", "recall_c1", "recall_c2", "recall_c3", "recall_c4"):
        table[col] = (100 * table[col]).round(1)
    table["total_cost"] = table["total_cost"].astype(int)
    kt = pd.DataFrame(k_rows).sort_values(["K", "method"]).round(1)
    kt["share_of_1to4_caught_%"] = (100 * kt["caught_1to4"] / int((y > 0).sum())).round(1)

    text = "\n".join([
        "# Final test result (scored once)",
        "",
        f"Date: {date.today().isoformat()}. Test set: {len(y):,} vehicles, {int((y > 0).sum())} in classes 1-4 "
        f"({int((y == 4).sum())} in class 4), scored at each vehicle's last readout. Models, risk factors and K "
        "were fixed on validation before this run. Costs are this project's assumptions.",
        "",
        markdown_table(table[["model", "risk_factor", "total_cost", "recall_1to4", "caught_1to4", "n_1to4",
                              "false_alarms", "recall_c1", "recall_c2", "recall_c3", "recall_c4", "accuracy"]]),
        "",
        "## Failures caught at each K (test)",
        "",
        markdown_table(kt[["K", "method", "caught_1to4", "share_of_1to4_caught_%", "caught_c4", "fleet_cost"]]),
        "",
    ])
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(text, encoding="utf-8")
    mlflow.set_experiment("final-test")
    with mlflow.start_run(run_name="final test (once)"):
        for r in rows[1:]:
            tag = "champion" if "champion" in r["model"] else "challenger"
            mlflow.log_metrics({f"test_{tag}_total_cost": float(r["total_cost"]),
                                f"test_{tag}_recall_1to4": float(r["recall_1to4"]),
                                f"test_{tag}_false_alarms": float(r["false_alarms"])})
        mlflow.log_artifact(str(RESULT))
    print(text)


if __name__ == "__main__":
    main()
