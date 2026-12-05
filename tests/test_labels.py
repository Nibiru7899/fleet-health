"""Label boundaries and censoring rules."""
import pandas as pd
import pytest

from src.labels import build_train_labels, time_left_to_class


@pytest.mark.parametrize(
    "time_left, expected",
    [
        (0.0, 4), (6.0, 4),
        (6.1, 3), (12.0, 3),
        (12.1, 2), (24.0, 2),
        (24.1, 1), (48.0, 1),
        (48.1, 0), (500.0, 0),
    ],
)
def test_boundaries(time_left: float, expected: int) -> None:
    assert time_left_to_class(time_left) == expected


def test_negative_time_left_rejected() -> None:
    with pytest.raises(ValueError):
        time_left_to_class(-0.1)


def test_censored_readouts_dropped() -> None:
    """Not repaired: keep only readouts more than 48 steps before the study end."""
    readouts = pd.DataFrame({
        "vehicle_id": [1, 1, 1, 2, 2, 2],
        "time_step":  [0.0, 40.0, 52.0, 0.0, 60.0, 95.0],
    })
    tte = pd.DataFrame({"vehicle_id": [1, 2], "length_of_study_time_step": [100.0, 100.0],
                        "in_study_repair": [0, 1]})
    out = build_train_labels(readouts, tte)

    # Vehicle 1, not repaired: time left 100, 60, 48. The 48 readout is censored (not > 48).
    v1 = out[out.vehicle_id == 1]
    assert v1.time_step.tolist() == [0.0, 40.0]
    assert v1.class_label.tolist() == [0, 0]

    # Vehicle 2, repaired: time left 100, 40, 5 -> every readout kept and labelled.
    v2 = out[out.vehicle_id == 2]
    assert v2.class_label.tolist() == [0, 1, 4]
