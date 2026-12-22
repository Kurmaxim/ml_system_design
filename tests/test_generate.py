import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.generate import generate


def small_config():
    path = Path(__file__).resolve().parents[1] / "configs" / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["data"]["period_days"] = {"train": 2, "test": 2, "replay": 9}
    return cfg


def test_reproducible_orders_and_separate_users():
    cfg = small_config()
    orders, events = generate(cfg)
    again, snapshots = generate(cfg)
    pd.testing.assert_frame_equal(orders, again)
    pd.testing.assert_frame_equal(events, snapshots)
    assert orders.order_id.is_unique and events.event_id.is_unique
    assert orders.predicted_at.is_monotonic_increasing
    assert orders.user_id.duplicated().any()
    assert orders.groupby("user_id").split.nunique().max() == 1
    assert orders.duration_h.between(1, 168).all()
    assert "noise" not in orders and "warehouse_load" not in orders


def test_delivery_formula_and_label_time():
    cfg = small_config()
    cfg["data"].update(distance_km=[100, 100], warehouse_load=[0.5, 0.5], noise_std_h=0)
    for rain, hours in [(0, 25), (1, 31)]:
        cfg["data"]["rain_p"] = rain
        orders, _ = generate(cfg)
        assert (orders.duration_h == hours).all()
        assert (orders.delivered_at == orders.predicted_at + pd.Timedelta(hours=hours)).all()
        delay = orders.label_available_at - orders.delivered_at
        assert delay.between(pd.Timedelta(0), pd.Timedelta(hours=1)).all()


def test_late_snapshots_do_not_change_orders():
    cfg = small_config()
    cfg["data"]["late_p"] = 0
    expected, timely = generate(cfg)
    cfg["data"]["late_p"] = 1
    orders, events = generate(cfg)
    pd.testing.assert_frame_equal(orders, expected)
    assert (timely.ingested_at < orders.predicted_at).all()
    late = events.iloc[1::2].reset_index(drop=True)
    assert (late.warehouse_id == orders.warehouse_id).all()
    assert (late.event_at < orders.predicted_at).all()
    assert (late.ingested_at > orders.predicted_at).all()


def test_distance_shift_starts_only_in_replay():
    cfg = small_config()
    orders, _ = generate(cfg)
    power = cfg["data"]["drift_power"]
    cfg["data"]["drift_power"] = 1
    original, _ = generate(cfg)
    shifted = (orders.split == "replay") & (orders.day >= cfg["data"]["drift_day"])
    assert shifted.any()
    expected = original.distance_km.copy()
    expected.loc[shifted] = 1000 * (expected.loc[shifted] / 1000) ** power
    np.testing.assert_allclose(orders.distance_km, expected)
