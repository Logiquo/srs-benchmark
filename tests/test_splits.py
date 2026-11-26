import numpy as np
import pandas as pd

from benchmark.evaluate import compute_delta_lapse, extract_eval_arrays


def test_compute_delta_lapse_monotonicity():
    card_ids = np.array([0, 0, 0, 0, 1, 1])
    days = np.array([0, 10, 40, 50, 0, 15], dtype=np.float64)
    ratings = np.array([3, 3, 1, 3, 3, 3])

    dl = compute_delta_lapse(card_ids, days, ratings)
    assert np.isnan(dl[0])
    assert dl[1] == 40.0
    assert dl[2] == 30.0
    assert np.isinf(dl[3])
    assert np.isnan(dl[4])
    assert np.isinf(dl[5])


def test_extract_eval_arrays_day_and_sec_modes():
    df = pd.DataFrame({
        "card_id": [0, 0, 0, 0],
        "day_offset": [0, 0, 10, 220],
        "elapsed_days": [-1, 0, 10, 210],
        "elapsed_seconds": [-1, 3600, 864000, 210 * 86400],
        "rating": [3, 3, 3, 1],
        "state": [0, 1, 2, 2],
        "duration": [1000, 1000, 1000, 1000],
    })

    idx_day, y_day, dt_day, dl_day = extract_eval_arrays(df, mode="day", follow_up_days=180)
    assert idx_day.tolist() == [2]
    assert y_day.tolist() == [1]
    assert dt_day.tolist() == [10.0]
    assert dl_day.tolist() == [220.0]

    idx_sec, _, dt_sec, _ = extract_eval_arrays(df, mode="sec", follow_up_days=180)
    assert idx_sec.tolist() == [1, 2]
    assert np.isclose(dt_sec[0], 3600 / 86400.0)
    assert np.isclose(dt_sec[1], 10.0)
