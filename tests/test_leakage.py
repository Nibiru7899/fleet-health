"""No future data: a readout's features must not change when later readouts change."""
import numpy as np
import pandas as pd

from src.features import COUNTERS, add_history_features


def _fake_readouts(seed: int = 0) -> pd.DataFrame:
    """Three vehicles with irregular time steps and increasing counters, deliberately shuffled."""
    rng = np.random.default_rng(seed)
    rows = []
    for vid in (1, 2, 3):
        t = np.cumsum(rng.uniform(0.5, 10, size=8))
        row = {"vehicle_id": vid, "time_step": t}
        for c in COUNTERS:
            row[c] = np.cumsum(rng.uniform(0, 100, size=8))
        rows.append(pd.DataFrame(row))
    return pd.concat(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


def test_features_ignore_future_readouts() -> None:
    raw = _fake_readouts()
    full = add_history_features(raw)

    cutoff = 30.0
    # Change every readout after the cutoff wildly, and also drop some of them.
    future = raw.time_step > cutoff
    altered = raw.copy()
    altered.loc[future, list(COUNTERS)] *= -1000
    altered = altered.drop(altered[future].index[::2])
    after = add_history_features(altered)

    key = ["vehicle_id", "time_step"]
    past_full = full[full.time_step <= cutoff].set_index(key).sort_index()
    past_after = after[after.time_step <= cutoff].set_index(key).sort_index()
    pd.testing.assert_frame_equal(past_full, past_after)


def test_features_do_not_mix_vehicles() -> None:
    """The first readout of every vehicle has no previous readout, so its dt and rates are NaN."""
    out = add_history_features(_fake_readouts())
    first = out.groupby("vehicle_id").head(1)
    assert first["dt"].isna().all()
    assert first[[f"{c}_rate" for c in COUNTERS]].isna().all().all()
    assert (first["n_readouts"] == 1).all()
