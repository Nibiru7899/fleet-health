"""Load a saved model and score vehicles: class probabilities, decision, cost avoided and why.

Shared by the API, the dashboard and the flows. A saved model is a joblib dict:
    {"model": object with predict_proba, "columns": [...], "risk_factor": float (optional), "name": str}

Run from the project root to write the fleet snapshot used by the API and dashboard:
    python -m src.predict
The snapshot scores the validation vehicles at their last readout. They stand in for the
"current fleet": this is simulated, there is no live data feed.
"""
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, ROOT
from src.evaluate import N_CLASSES, expected_cost, predict_min_cost, scale_risk
from src.features import build_features, last_readout
from src.schedule import cost_avoided, service_class

MODELS_DIR = ROOT / "models"
CHAMPION_PATH = MODELS_DIR / "champion.joblib"
FALLBACK_PATH = MODELS_DIR / "lightgbm_history.joblib"
FLEET_PATH = PROCESSED_DIR / "fleet_scores.parquet"
PROBA_COLS = [f"p{k}" for k in range(N_CLASSES)]


def load_model(path: Path | None = None) -> dict:
    """Load the champion (or a given file); fall back to the Part 2 LightGBM if no champion exists."""
    path = path or (CHAMPION_PATH if CHAMPION_PATH.exists() else FALLBACK_PATH)
    saved = joblib.load(path)
    saved.setdefault("name", path.stem)
    saved.setdefault("risk_factor", 1.0)
    return saved


def predict_proba(saved: dict, feats: pd.DataFrame) -> np.ndarray:
    """Class probabilities for feature rows, with the model's risk factor applied."""
    model = saved["model"]
    x = feats if hasattr(model, "imputer") else feats[saved["columns"]]  # survival model selects its own columns
    return scale_risk(model.predict_proba(x), saved.get("risk_factor", 1.0))


def explain(saved: dict, feats: pd.DataFrame, n: int = 3) -> list[list[str]]:
    """Short reasons per vehicle.

    LightGBM: the n features pushing most towards failure (classes 1-4), from LightGBM's own
    per-feature contributions (pred_contrib) of the uncalibrated model.
    Survival forest: the n features where the truck is most unusual versus the training fleet.
    """
    model = saved["model"]
    if hasattr(model, "unusual_features"):
        return model.unusual_features(feats, n)
    try:
        booster = model.estimator.estimator.booster_
    except AttributeError:
        return [[] for _ in range(len(feats))]
    cols = saved["columns"]
    contrib = booster.predict(feats[cols], pred_contrib=True)  # (n, classes * (features + 1))
    contrib = contrib.reshape(len(feats), N_CLASSES, len(cols) + 1)[:, :, :-1]
    # Softmax: the odds of class k against class 0 move with (contribution to k) - (contribution to 0).
    # Average that over classes 1-4, weighted by how likely each failure class is for this truck.
    raw = booster.predict(feats[cols])
    w = raw[:, 1:] / raw[:, 1:].sum(axis=1, keepdims=True)
    contrib = ((contrib[:, 1:, :] - contrib[:, :1, :]) * w[:, :, None]).sum(axis=1)
    top = np.argsort(-contrib, axis=1)[:, :n]
    return [[cols[j] for j in row] for row in top]


def score(saved: dict, readouts: pd.DataFrame, specs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Score each vehicle at its latest readout. Uses only the readouts given (no future data)."""
    feats = last_readout(build_features(readouts, specs))
    proba = predict_proba(saved, feats)
    ec = expected_cost(proba)
    out = pd.DataFrame(proba, columns=PROBA_COLS)
    out.insert(0, "vehicle_id", feats["vehicle_id"].to_numpy())
    out.insert(1, "time_step", feats["time_step"].to_numpy().astype(float))
    out["predicted_class"] = predict_min_cost(proba)
    out["expected_cost_if_ignored"] = ec[:, 0]
    out["cost_avoided"] = cost_avoided(proba)
    out["service_class"] = service_class(proba)
    out["top_reasons"] = [", ".join(r) for r in explain(saved, feats)]
    return out.sort_values("cost_avoided", ascending=False).reset_index(drop=True)


def write_fleet_snapshot(saved: dict | None = None) -> pd.DataFrame:
    """Score the validation vehicles (simulated current fleet) and save them for the API/dashboard."""
    saved = saved or load_model()
    p = PROCESSED_DIR.as_posix()
    readouts = duckdb.sql(f"SELECT * FROM '{p}/validation_operational_readouts.parquet'").df()
    specs = duckdb.sql(f"SELECT * FROM '{p}/validation_specifications.parquet'").df()
    fleet = score(saved, readouts, specs)
    fleet["model"] = saved["name"]
    fleet.to_parquet(FLEET_PATH, index=False)
    return fleet


if __name__ == "__main__":
    f = write_fleet_snapshot()
    print(f"wrote {FLEET_PATH} ({len(f):,} vehicles, model {f['model'].iloc[0]})")
    print(f.head(5)[["vehicle_id", "predicted_class", "cost_avoided", "top_reasons"]].to_string(index=False))
