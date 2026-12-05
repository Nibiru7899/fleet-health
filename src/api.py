"""FastAPI service: score vehicles and answer "which K trucks should the workshop take, and why?"

Also serves the React app (web/dist) at / when it has been built.
Run locally:  uvicorn src.api:app --reload
Docs:         http://localhost:8000/docs
"""
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import json
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import numpy as np

from src.config import PROCESSED_DIR, ROOT
from src.evaluate import break_even_risk, cost_matrix
from src.features import SPEC_COLS, sensor_columns
from src.predict import FLEET_PATH, PROBA_COLS, load_model, score
from src.schedule import plan_fleet
from src.summary import SUMMARY_PATH

WEB_DIST = ROOT / "web" / "dist"
LABELS_PATH = PROCESSED_DIR / "validation_labels.parquet"  # known outcomes of the simulated fleet

STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the model and the fleet snapshot once at start-up."""
    STATE["model"] = load_model()
    STATE["fleet"] = pd.read_parquet(FLEET_PATH) if FLEET_PATH.exists() else None
    STATE["summary"] = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else None
    fleet = STATE["fleet"]
    if fleet is not None and LABELS_PATH.exists():
        labels = pd.read_parquet(LABELS_PATH).set_index("vehicle_id")["class_label"]
        STATE["fleet_labels"] = labels.reindex(fleet["vehicle_id"]).to_numpy()
    yield
    STATE.clear()


app = FastAPI(title="Fleet Health", version="1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    """Readouts of one or more vehicles (all readouts so far, any order) and their specifications."""
    readouts: list[dict[str, float | int | None]] = Field(
        ..., description="Each item: vehicle_id, time_step and the 105 sensor columns (e.g. '171_0')."
    )
    specifications: list[dict[str, str | int]] | None = Field(
        None, description="Optional. Each item: vehicle_id and Spec_0 .. Spec_7 (e.g. 'Cat0')."
    )


class VehicleScore(BaseModel):
    vehicle_id: int
    time_step: float
    probabilities: dict[str, float]
    predicted_class: int
    expected_cost_if_ignored: float
    cost_avoided: float
    service_class: int
    top_reasons: str


def _to_scores(df: pd.DataFrame) -> list[VehicleScore]:
    return [
        VehicleScore(
            vehicle_id=int(r.vehicle_id), time_step=float(r.time_step),
            probabilities={f"class_{k}": round(float(getattr(r, c)), 6) for k, c in enumerate(PROBA_COLS)},
            predicted_class=int(r.predicted_class), expected_cost_if_ignored=round(float(r.expected_cost_if_ignored), 3),
            cost_avoided=round(float(r.cost_avoided), 3), service_class=int(r.service_class),
            top_reasons=str(r.top_reasons),
        )
        for r in df.itertuples(index=False)
    ]


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness check plus which model is loaded."""
    fleet = STATE.get("fleet")
    return {"status": "ok", "model": STATE["model"]["name"],
            "risk_factor": STATE["model"].get("risk_factor", 1.0),
            "fleet_vehicles": 0 if fleet is None else len(fleet)}


@app.post("/predict", response_model=list[VehicleScore])
def predict(req: PredictRequest) -> list[VehicleScore]:
    """Score each vehicle at its latest readout, using only the readouts sent."""
    readouts = pd.DataFrame(req.readouts)
    missing = [c for c in ["vehicle_id", "time_step", *sensor_columns()] if c not in readouts.columns]
    if missing:
        raise HTTPException(422, f"readouts are missing columns: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    readouts["vehicle_id"] = readouts["vehicle_id"].astype("int64")
    for c in ["time_step", *sensor_columns()]:
        readouts[c] = pd.to_numeric(readouts[c], errors="coerce").astype("float64")
    specs = None
    if req.specifications:
        specs = pd.DataFrame(req.specifications)
        specs["vehicle_id"] = specs["vehicle_id"].astype("int64")
        specs = specs.reindex(columns=["vehicle_id", *SPEC_COLS])
    return _to_scores(score(STATE["model"], readouts, specs))


@app.get("/schedule", response_model=list[VehicleScore])
def schedule(k: int = Query(100, ge=1, le=10000, description="Workshop capacity: number of trucks")) -> list[VehicleScore]:
    """The K trucks with the largest expected cost avoided in the fleet snapshot (simulated fleet)."""
    fleet = STATE.get("fleet")
    if fleet is None:
        raise HTTPException(503, "no fleet snapshot: run `python -m src.predict` first")
    return _to_scores(fleet.head(k))


@app.get("/plan")
def plan(
    visit_cost: float = Query(7.0, ge=0, le=100000, description="Cost of servicing a truck that was not going to fail"),
    breakdown_cost: float = Query(500.0, gt=0, le=1000000, description="Cost of missing a truck that fails within 6 steps"),
    k: int | None = Query(100, ge=1, le=10000, description="Capacity in trucks (ignored when hours is given)"),
    hours: float | None = Query(None, gt=0, le=100000, description="Capacity in workshop hours: plan with a knapsack"),
    hours_early: float = Query(4.0, gt=0, le=1000, description="Hours for an early-warning check (act as 24-48 or 12-24)"),
    hours_late: float = Query(8.0, gt=0, le=1000, description="Hours for a near-failure repair (act as 6-12 or 0-6)"),
) -> dict[str, Any]:
    """A service plan for the fleet snapshot under the workshop's own prices and capacity.

    Costs, capacity and job hours are the planner's assumptions. The fleet is simulated (validation trucks
    at their last readout), so the outcome block shows what the plan would have caught on known outcomes.
    """
    fleet = STATE.get("fleet")
    if fleet is None:
        raise HTTPException(503, "no fleet snapshot: run `python -m src.predict` first")
    matrix = cost_matrix(visit_cost, breakdown_cost)
    proba = fleet[PROBA_COLS].to_numpy()
    p = plan_fleet(proba, matrix, k=None if hours else k, capacity_hours=hours,
                   hours_early=hours_early, hours_late=hours_late)
    chosen = p["chosen"]
    worth = int((p["cost_avoided"] > 0).sum())
    out: dict[str, Any] = {
        "settings": {"visit_cost": visit_cost, "breakdown_cost": breakdown_cost,
                     "capacity": {"hours": hours} if hours else {"trucks": k},
                     "hours_early": hours_early, "hours_late": hours_late},
        "matrix": matrix.tolist(),
        "break_even_risk": break_even_risk(visit_cost, breakdown_cost),
        "worth_servicing": worth,
        "chosen": [{"vehicle_id": int(fleet["vehicle_id"].iat[i]), "act_class": int(p["act_class"][i]),
                    "cost_avoided": round(float(p["cost_avoided"][i]), 3), "hours": float(p["hours"][i])}
                   for i in chosen],
        "totals": {"trucks": int(len(chosen)), "hours": float(p["hours"][chosen].sum()),
                   "expected_cost_avoided": round(float(p["cost_avoided"][chosen].sum()), 1)},
        "outcome": None,
    }
    y = STATE.get("fleet_labels")
    if y is not None and not np.isnan(y).any():
        y = y.astype(int)
        pred = np.zeros_like(y)
        pred[chosen] = p["act_class"][chosen]
        floor = float(matrix[y, 0].sum())
        cost = float(matrix[y, pred].sum())
        out["outcome"] = {
            "fleet": "validation trucks at their last readout (simulated fleet)",
            "failing": int((y > 0).sum()),
            "caught": int((y[chosen] > 0).sum()),
            "random_expected": round(len(chosen) * float((y > 0).mean()), 2),
            "floor_cost": floor,
            "plan_cost": cost,
            "saving_pct": round(100 * (1 - cost / floor), 1),
        }
    return out


@app.get("/summary")
def summary() -> dict[str, Any]:
    """Evidence for the app: test-set results (scored once) and the validation catch curve."""
    if STATE.get("summary") is None:
        raise HTTPException(503, "no summary: run `python -m src.summary` first")
    return STATE["summary"]


# The React app, mounted last so the API routes above take precedence.
if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
