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

from src.features import SPEC_COLS, sensor_columns
from src.config import ROOT
from src.predict import FLEET_PATH, PROBA_COLS, load_model, score
from src.summary import SUMMARY_PATH

WEB_DIST = ROOT / "web" / "dist"

STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the model and the fleet snapshot once at start-up."""
    STATE["model"] = load_model()
    STATE["fleet"] = pd.read_parquet(FLEET_PATH) if FLEET_PATH.exists() else None
    STATE["summary"] = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else None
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


@app.get("/summary")
def summary() -> dict[str, Any]:
    """Evidence for the app: test-set results (scored once) and the validation catch curve."""
    if STATE.get("summary") is None:
        raise HTTPException(503, "no summary: run `python -m src.summary` first")
    return STATE["summary"]


# The React app, mounted last so the API routes above take precedence.
if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
