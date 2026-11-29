import numpy as np
import pandas as pd

from benchmark.evaluate import extract_eval_arrays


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

    idx_day, y_day, dt_day = extract_eval_arrays(df, mode="day")
    assert idx_day.tolist() == [2, 3]
    assert y_day.tolist() == [1, 0]
    assert dt_day.tolist() == [10.0, 210.0]

    idx_sec, y_sec, dt_sec = extract_eval_arrays(df, mode="sec")
    assert idx_sec.tolist() == [1, 2, 3]
    assert y_sec.tolist() == [1, 1, 0]
    assert np.isclose(dt_sec[0], 3600 / 86400.0)
    assert np.isclose(dt_sec[1], 10.0)
    assert np.isclose(dt_sec[2], 210.0)
