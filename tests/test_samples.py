import pandas as pd
import pytest

from src.samples import closed_days, split_orders


def test_last_hour_and_full_cohort():
    start = pd.Timestamp("2026-03-01", tz="UTC")
    orders = pd.DataFrame({
        "user_id": ["u", "u"],
        "predicted_at": [start, start + pd.Timedelta(hours=1)],
        "duration_h": [12, 14],
        "label_available_at": [start + pd.Timedelta(hours=12), start + pd.Timedelta(hours=14)],
    })
    early, stats = closed_days(orders, start + pd.Timedelta(hours=169), 169)
    assert early.empty and stats["immature"] == 1 and stats["waiting_for_day"] == 1
    ready, _ = closed_days(orders, start + pd.Timedelta(hours=170), 169)
    assert len(ready) == 2
    orders.loc[1, "label_available_at"] = start + pd.Timedelta(hours=171)
    assert closed_days(orders, start + pd.Timedelta(hours=170), 169)[0].empty


def test_no_user_overlap():
    frame = pd.DataFrame({"user_id": ["u", "u"], "split": ["train", "valid"]})
    with pytest.raises(ValueError, match="пересечение"):
        split_orders(frame, {})
