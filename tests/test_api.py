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


@pytest.mark.skipif(not __import__("src.summary", fromlist=["SUMMARY_PATH"]).SUMMARY_PATH.exists(), reason="no summary.json")
def test_summary_shape(client) -> None:
    s = client.get("/summary").json()
    v = s["validation"]
    assert len(v["caught_by_k"]) == len(v["random_by_k"])
    assert v["caught_by_k"] == sorted(v["caught_by_k"])      # catches can only grow with K
    assert v["caught_by_k"][-1] <= v["failing"]
    assert s["test"]["models"], "test table parsed"


def test_ui_served_when_built(client) -> None:
    from src.api import WEB_DIST
    if not WEB_DIST.exists():
        pytest.skip("web/dist not built")
    r = client.get("/")
    assert r.status_code == 200 and "<div id=\"root\">" in r.text


@pytest.mark.skipif(not FLEET_PATH.exists(), reason="no fleet snapshot")
def test_plan_default_matches_schedule(client) -> None:
    plan = client.get("/plan", params={"k": 20}).json()
    top = client.get("/schedule", params={"k": 20}).json()
    assert [c["vehicle_id"] for c in plan["chosen"]] == [t["vehicle_id"] for t in top]


@pytest.mark.skipif(not FLEET_PATH.exists(), reason="no fleet snapshot")
def test_plan_hours_capacity(client) -> None:
    plan = client.get("/plan", params={"hours": 120, "visit_cost": 25, "hours_early": 3, "hours_late": 9}).json()
    assert plan["totals"]["hours"] <= 120
    assert all(c["cost_avoided"] > 0 for c in plan["chosen"])
    assert plan["matrix"][0][1] == 25
