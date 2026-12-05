"""Training labels: time left before failure, turned into one of five classes.

Convention (this project's choice, see context.md):
    class 0: time left > 48
    class 1: 24 < time left <= 48
    class 2: 12 < time left <= 24
    class 3:  6 < time left <= 12
    class 4:  0 <= time left <= 6
"""
import duckdb
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR

# Upper edges of classes 4, 3, 2, 1. Anything above the last edge is class 0.
EDGES: tuple[float, ...] = (6.0, 12.0, 24.0, 48.0)
CLASS_FOR_BIN: tuple[int, ...] = (4, 3, 2, 1, 0)


def time_left_to_class(time_left: np.ndarray | pd.Series | float) -> np.ndarray:
    """Map time left (in time steps) to a class 0-4. Edges are inclusive on the upper side."""
    t = np.asarray(time_left, dtype=float)
    if np.any(t < 0) or np.any(np.isnan(t)):
        raise ValueError("time left must be a non-negative number")
    # right=True: a value equal to an edge falls into the lower bin, e.g. 48 -> class 1.
    bins = np.digitize(t, EDGES, right=True)
    return np.asarray(CLASS_FOR_BIN)[bins]


def build_train_labels(readouts: pd.DataFrame, tte: pd.DataFrame) -> pd.DataFrame:
    """Label each training readout, dropping readouts whose class is unknown.

    readouts needs `vehicle_id`, `time_step`.
    tte needs `vehicle_id`, `length_of_study_time_step`, `in_study_repair`.
    Returns readouts' keys plus `time_left`, `in_study_repair` and `class_label`.
    """
    df = readouts[["vehicle_id", "time_step"]].merge(
        tte[["vehicle_id", "length_of_study_time_step", "in_study_repair"]],
        on="vehicle_id",
        how="inner",
        validate="many_to_one",
    )
    df["time_left"] = df["length_of_study_time_step"] - df["time_step"]
    repaired = df["in_study_repair"] == 1
    # Not repaired and close to the end of the study: it might have failed right after,
    # so we do not know its class. Drop these (right-censored readouts).
    known = repaired | (df["time_left"] > EDGES[-1])
    df = df.loc[known].copy()
    df["class_label"] = time_left_to_class(df["time_left"])
    return df.drop(columns="length_of_study_time_step").reset_index(drop=True)


def label_summary() -> None:
    """Print how many training readouts are kept, dropped and in each class."""
    p = PROCESSED_DIR.as_posix()
    readouts = duckdb.sql(
        f"SELECT vehicle_id, time_step FROM '{p}/train_operational_readouts.parquet'"
    ).df()
    tte = duckdb.sql(f"SELECT * FROM '{p}/train_tte.parquet'").df()
    labels = build_train_labels(readouts, tte)
    dropped = len(readouts) - len(labels)
    print(f"readouts: {len(readouts):,}  kept: {len(labels):,}  "
          f"dropped (censored): {dropped:,} ({dropped / len(readouts):.1%})")
    counts = labels["class_label"].value_counts().sort_index()
    print((pd.DataFrame({"readouts": counts, "pct": (100 * counts / counts.sum()).round(2)})
           .to_string()))
    print("repaired vehicles with at least one class 4 readout:",
          labels.loc[labels.class_label == 4, "vehicle_id"].nunique())


if __name__ == "__main__":
    label_summary()
