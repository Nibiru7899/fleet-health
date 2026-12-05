"""Features built only from the current and earlier readouts of the same vehicle.

Part 1 starts this module with the simplest history features, so the leakage test has
something real to check. Part 2 adds more (histogram shares, longer windows).
"""
import pandas as pd

COUNTERS: tuple[str, ...] = ("171_0", "666_0", "427_0", "837_0", "309_0", "835_0", "370_0", "100_0")


def add_history_features(readouts: pd.DataFrame) -> pd.DataFrame:
    """Add per-vehicle features that look only backwards in time.

    - `dt`: time steps since the vehicle's previous readout (NaN for its first readout)
    - `n_readouts`: how many readouts the vehicle has had so far, including this one
    - `<counter>_rate`: counter change since the previous readout divided by `dt`
    """
    df = readouts.sort_values(["vehicle_id", "time_step"]).reset_index(drop=True)
    g = df.groupby("vehicle_id", sort=False)
    df["dt"] = g["time_step"].diff()
    df["n_readouts"] = g.cumcount() + 1
    for c in COUNTERS:
        df[f"{c}_rate"] = g[c].diff() / df["dt"]
    return df
