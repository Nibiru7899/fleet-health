"""Data checks catch broken data."""
import numpy as np
import pandas as pd
import pandera.errors
import pytest

from src.checks import LABELS_SCHEMA, readouts_schema
from src.features import sensor_columns


def _good_readouts() -> pd.DataFrame:
    df = pd.DataFrame({"vehicle_id": [1, 1, 2], "time_step": [0.0, 5.0, 0.0]})
    for c in sensor_columns():
        df[c] = [1.0, 2.0, 3.0]
    return df


def test_good_readouts_pass() -> None:
    readouts_schema().validate(_good_readouts())


@pytest.mark.parametrize("breakage", ["negative", "duplicate", "extra_column", "too_many_missing"])
def test_bad_readouts_fail(breakage: str) -> None:
    df = _good_readouts()
    if breakage == "negative":
        df.loc[0, "171_0"] = -1.0
    elif breakage == "duplicate":
        df.loc[1, "time_step"] = 0.0
    elif breakage == "extra_column":
        df["future_info"] = 1.0
    else:
        df["171_0"] = np.nan
    with pytest.raises((pandera.errors.SchemaError, pandera.errors.SchemaErrors)):
        readouts_schema().validate(df, lazy=True)


def test_labels_out_of_range_fail() -> None:
    with pytest.raises((pandera.errors.SchemaError, pandera.errors.SchemaErrors)):
        LABELS_SCHEMA.validate(pd.DataFrame({"vehicle_id": [1], "class_label": [5]}), lazy=True)
