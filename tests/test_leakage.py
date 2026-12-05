"""No future data: a readout's features must not change when later readouts change."""
import numpy as np
import pandas as pd

from src.features import COUNTERS, build_features, sensor_columns


def _fake_readouts(seed: int = 0, n: int = 12) -> pd.DataFrame:
    """Three vehicles with irregular time steps and growing counters and bins, shuffled."""
    rng = np.random.default_rng(seed)
    rows = []
    for vid in (1, 2, 3):
        row = {"vehicle_id": vid, "time_step": np.cumsum(rng.uniform(0.5, 10, size=n))}
        for c in sensor_columns():
            row[c] = np.cumsum(rng.uniform(0, 100, size=n))
        rows.append(pd.DataFrame(row))
    return pd.concat(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


def _fake_specs() -> pd.DataFrame:
    return pd.DataFrame({"vehicle_id": [1, 2, 3], **{f"Spec_{i}": ["Cat0", "Cat1", "Cat0"] for i in range(8)}})


def test_features_ignore_future_readouts() -> None:
    raw = _fake_readouts()
    full = build_features(raw, _fake_specs())

    cutoff = 40.0
    # Change every readout after the cutoff wildly, and drop half of them.
    future = raw.time_step > cutoff
    altered = raw.copy()
    altered.loc[future, sensor_columns()] *= 1000
    altered = altered.drop(altered[future].index[::2])
    after = build_features(altered, _fake_specs())

    key = ["vehicle_id", "time_step"]
    past_full = full[full.time_step <= cutoff].set_index(key).sort_index()
    past_after = after[after.time_step <= cutoff].set_index(key).sort_index()
    assert len(past_full) > 3
    pd.testing.assert_frame_equal(past_full, past_after)


def test_features_do_not_mix_vehicles() -> None:
    """A vehicle's first readout has no previous readout, so dt and step rates are NaN."""
    out = build_features(_fake_readouts())
    first = out.groupby("vehicle_id").head(1)
    assert first["dt"].isna().all()
    assert first[[f"{c}_rate" for c in COUNTERS]].isna().all().all()
    assert (first["n_readouts"] == 1).all()
