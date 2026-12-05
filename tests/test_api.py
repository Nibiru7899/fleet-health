"""API: health, predict on raw readouts, schedule. Skipped when no trained model exists (e.g. in CI)."""
import numpy as np
import pytest

from src.features import sensor_columns
from src.predict import CHAMPION_PATH, FALLBACK_PATH, FLEET_PATH

pytestmark = pytest.mark.skipif(
    not (CHAMPION_PATH.exists() or FALLBACK_PATH.exists()), reason="no trained model (run src.train first)"
)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from src.api import app
    with TestClient(app) as c:
        yield c


def _readouts(vehicle_id: int, n: int = 6) -> list[dict]:
    rng = np.random.default_rng(vehicle_id)
    cum = np.cumsum(rng.uniform(0, 50, size=(n, len(sensor_columns()))), axis=0)
    return [{"vehicle_id": vehicle_id, "time_step": float(5 * i), **dict(zip(sensor_columns(), map(float, row)))}
            for i, row in enumerate(cum)]


def test_health(client) -> None:
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_two_vehicles(client) -> None:
    body = {"readouts": _readouts(1) + _readouts(2),
            "specifications": [{"vehicle_id": v, **{f"Spec_{i}": "Cat0" for i in range(8)}} for v in (1, 2)]}
    r = client.post("/predict", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert {o["vehicle_id"] for o in out} == {1, 2}
    for o in out:
        assert abs(sum(o["probabilities"].values()) - 1) < 1e-4
        assert o["time_step"] == 25.0        # scored at the latest readout
        assert 0 <= o["predicted_class"] <= 4


def test_predict_rejects_missing_columns(client) -> None:
    r = client.post("/predict", json={"readouts": [{"vehicle_id": 1, "time_step": 0.0}]})
    assert r.status_code == 422


@pytest.mark.skipif(not FLEET_PATH.exists(), reason="no fleet snapshot")
def test_schedule_sorted(client) -> None:
    out = client.get("/schedule", params={"k": 20}).json()
    assert len(out) == 20
    avoided = [o["cost_avoided"] for o in out]
    assert avoided == sorted(avoided, reverse=True)
