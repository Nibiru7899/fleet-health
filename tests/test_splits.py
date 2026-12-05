"""No vehicle may appear in more than one of train, validation and test."""
import duckdb
import pytest

from src.config import PROCESSED_DIR

SPLITS = ("train", "validation", "test")
FILES = [PROCESSED_DIR / f"{s}_operational_readouts.parquet" for s in SPLITS]

needs_data = pytest.mark.skipif(
    not all(f.exists() for f in FILES), reason="run `python -m src.ingest` first (data is not in git)"
)


@needs_data
def test_no_vehicle_in_two_splits() -> None:
    ids = {
        s: set(duckdb.sql(f"SELECT DISTINCT vehicle_id FROM '{f.as_posix()}'").df().vehicle_id)
        for s, f in zip(SPLITS, FILES)
    }
    assert not ids["train"] & ids["validation"]
    assert not ids["train"] & ids["test"]
    assert not ids["validation"] & ids["test"]


@needs_data
def test_labels_match_readout_vehicles() -> None:
    """Every vehicle with readouts has exactly one label / tte row, and vice versa."""
    p = PROCESSED_DIR.as_posix()
    for split, target in (("train", "tte"), ("validation", "labels"), ("test", "labels")):
        bad = duckdb.sql(f"""
            SELECT count(*) FROM (SELECT DISTINCT vehicle_id FROM '{p}/{split}_operational_readouts.parquet') r
            FULL JOIN '{p}/{split}_{target}.parquet' t USING (vehicle_id)
            WHERE r.vehicle_id IS NULL OR t.vehicle_id IS NULL
        """).fetchall()[0][0]
        assert bad == 0, split
