"""Features built only from the current and earlier readouts of the same vehicle.

Every function here sorts by (vehicle_id, time_step) and only looks backwards
(groupby + diff/shift/cumulative), so a readout's features never use a later readout.
tests/test_leakage.py checks this.
"""
import numpy as np
import pandas as pd

COUNTERS: tuple[str, ...] = ("171_0", "666_0", "427_0", "837_0", "309_0", "835_0", "370_0", "100_0")
HISTOGRAMS: dict[str, int] = {"167": 10, "272": 10, "291": 11, "158": 10, "459": 20, "397": 36}
SPEC_COLS: tuple[str, ...] = tuple(f"Spec_{i}" for i in range(8))
WINDOW: int = 5  # number of readouts back used for the "recent" rates and shares


def histogram_columns(prefix: str) -> list[str]:
    """Column names of one histogram, e.g. 167 -> ['167_0', ..., '167_9']."""
    return [f"{prefix}_{i}" for i in range(HISTOGRAMS[prefix])]


def sensor_columns() -> list[str]:
    """All 105 raw sensor columns, in file order: counters first, then histogram bins."""
    return list(COUNTERS) + [c for p in HISTOGRAMS for c in histogram_columns(p)]


def _sorted(readouts: pd.DataFrame) -> pd.DataFrame:
    return readouts.sort_values(["vehicle_id", "time_step"]).reset_index(drop=True)


def add_history_features(readouts: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Add per-vehicle features that look only backwards in time.

    - `dt`: time steps since the vehicle's previous readout (NaN for its first readout)
    - `n_readouts`: how many readouts the vehicle has had so far, including this one
    - `<counter>_rate`: counter change since the previous readout divided by `dt`
    - `<counter>_rate_w`: change over the last `window` readouts divided by the time between them
      (NaN until the vehicle has `window` earlier readouts)
    - `<counter>_rate_all`: change since the vehicle's first readout divided by the time since then
    """
    df = _sorted(readouts)
    g = df.groupby("vehicle_id", sort=False)
    t = df["time_step"]
    df["dt"] = g["time_step"].diff()
    df["n_readouts"] = g.cumcount() + 1
    dt_w = t - g["time_step"].shift(window)
    dt_all = (t - g["time_step"].transform("first")).replace(0, np.nan)
    new = {}
    for c in COUNTERS:
        new[f"{c}_rate"] = g[c].diff() / df["dt"]
        new[f"{c}_rate_w"] = (df[c] - g[c].shift(window)) / dt_w
        new[f"{c}_rate_all"] = (df[c] - g[c].transform("first")) / dt_all
    return pd.concat([df, pd.DataFrame(new)], axis=1)


def add_histogram_shares(readouts: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Add each bin's share of its histogram, overall and over the last `window` readouts.

    The histograms accumulate over the vehicle's life, so the raw bins mostly measure age.
    - `<bin>_share`: bin / sum of all bins of that histogram (same readout only)
    - `<bin>_share_w`: increase of the bin over the last `window` readouts divided by the
      increase of the whole histogram (what the vehicle did recently)
    """
    df = _sorted(readouts)
    g = df.groupby("vehicle_id", sort=False)
    new = {}
    for p in HISTOGRAMS:
        cols = histogram_columns(p)
        total = df[cols].sum(axis=1, min_count=1).replace(0, np.nan)
        recent = df[cols] - g[cols].shift(window)
        recent_total = recent.sum(axis=1, min_count=1).replace(0, np.nan)
        for c in cols:
            new[f"{c}_share"] = df[c] / total
            new[f"{c}_share_w"] = recent[c] / recent_total
    return pd.concat([df, pd.DataFrame(new)], axis=1)


def build_features(readouts: pd.DataFrame, specs: pd.DataFrame | None = None) -> pd.DataFrame:
    """All Part 2 features for every readout: raw, history, histogram shares and specs.

    Specs are fixed per vehicle, so joining them adds no future information.
    Specs become pandas categoricals so LightGBM can use them directly.
    """
    df = add_histogram_shares(add_history_features(readouts))
    float_cols = df.columns.difference(["vehicle_id"])
    df[float_cols] = df[float_cols].astype("float32")
    if specs is not None:
        df = df.merge(specs, on="vehicle_id", how="left", validate="many_to_one")
        for c in SPEC_COLS:
            df[c] = df[c].astype("category")
    return df


def last_readout(features: pd.DataFrame) -> pd.DataFrame:
    """Keep each vehicle's latest readout (what validation and test labels refer to)."""
    return features.sort_values(["vehicle_id", "time_step"]).groupby("vehicle_id").tail(1).reset_index(drop=True)
