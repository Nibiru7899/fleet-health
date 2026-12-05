"""Data checks with Pandera: column names, types, ranges, uniqueness and missing values.

Run from the project root:  python -m src.checks
Fails loudly (SchemaErrors) if a file breaks a rule. Used at the start of the Prefect flow.
"""
import duckdb
import pandas as pd
import pandera.pandas as pa

from src.config import PROCESSED_DIR
from src.features import SPEC_COLS, sensor_columns

MAX_MISSING_SHARE: float = 0.02  # observed worst column is 0.86% (context.md); alert above 2%


def readouts_schema() -> pa.DataFrameSchema:
    """vehicle_id, time_step and 105 non-negative sensor columns; one row per (vehicle, time_step)."""
    sensors = {c: pa.Column(float, pa.Check.ge(0), nullable=True) for c in sensor_columns()}
    return pa.DataFrameSchema(
        {"vehicle_id": pa.Column(int, pa.Check.ge(0)), "time_step": pa.Column(float, pa.Check.ge(0)), **sensors},
        unique=["vehicle_id", "time_step"],
        checks=pa.Check(lambda df: df[sensor_columns()].isna().mean().max() <= MAX_MISSING_SHARE,
                        error=f"a sensor column has more than {MAX_MISSING_SHARE:.0%} missing values"),
        strict=True,
    )


TTE_SCHEMA = pa.DataFrameSchema({
    "vehicle_id": pa.Column(int, unique=True),
    "length_of_study_time_step": pa.Column(float, pa.Check.gt(0)),
    "in_study_repair": pa.Column(int, pa.Check.isin([0, 1])),
}, strict=True)

LABELS_SCHEMA = pa.DataFrameSchema({
    "vehicle_id": pa.Column(int, unique=True),
    "class_label": pa.Column(int, pa.Check.isin([0, 1, 2, 3, 4])),
}, strict=True)

SPECS_SCHEMA = pa.DataFrameSchema(
    {"vehicle_id": pa.Column(int, unique=True),
     **{c: pa.Column(str, pa.Check.str_matches(r"^Cat\d+$")) for c in SPEC_COLS}},
    strict=True,
)


def check_split(split: str) -> dict[str, int]:
    """Validate every file of one split. Returns row counts per file."""
    p = PROCESSED_DIR.as_posix()

    def load(name: str) -> pd.DataFrame:
        return duckdb.sql(f"SELECT * FROM '{p}/{split}_{name}.parquet'").df()

    counts = {}
    readouts = load("operational_readouts")
    readouts_schema().validate(readouts, lazy=True)
    counts["readouts"] = len(readouts)
    SPECS_SCHEMA.validate(load("specifications"), lazy=True)
    target = load("tte" if split == "train" else "labels")
    (TTE_SCHEMA if split == "train" else LABELS_SCHEMA).validate(target, lazy=True)
    counts["vehicles"] = len(target)
    return counts


def check_all() -> dict[str, dict[str, int]]:
    """Validate train, validation and test."""
    return {s: check_split(s) for s in ("train", "validation", "test")}


if __name__ == "__main__":
    for split, counts in check_all().items():
        print(f"{split:<11} OK  {counts}")
