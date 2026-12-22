import pandas as pd
import pytest

from src.evaluate import conformal_radius, metrics, paired_bootstrap, slice_table


def test_underestimation_and_clipped_intervals():
    m = metrics([1, 15, 167], [1, 13, 168], radius=1)
    assert m["n"] == 3 and m["mae_h"] == 1
    assert m["under_count"] == 1 and m["under_rate"] == pytest.approx(1 / 3)
    assert m["under_h"] == pytest.approx(2 / 3)
    assert m["under_cond_h"] == 2
    assert m["covered"] == 2 and m["coverage"] == pytest.approx(2 / 3)
    assert m["width_h"] == pytest.approx(4 / 3)
    assert metrics([1], [1])["under_cond_h"] is None


def test_conformal_rank_and_small_sample():
    y, pred = [13, 10, 11, 17], [10] * 4
    assert conformal_radius(y, pred, level=0.5) == 3
    assert conformal_radius(y, pred, level=0.9) == 7


def test_paired_bootstrap_keeps_orders_together():
    # У первого покупателя одна ошибка уменьшилась на час, а вторая выросла на час.
    stats = paired_bootstrap(["a", "a", "b"], [10] * 3, [14, 12, 10], [13] * 3)
    assert stats["n_users"] == 2
    assert stats["delta_h"] == 1
    assert stats["low_h"] == 0 and stats["high_h"] == 3


def test_slice_boundaries_and_intersection():
    frame = pd.DataFrame({
        "duration_h": [10, 20, 30], "distance_km": [800, 400, 850],
        "weather": ["rain", "rain", "dry"], "warehouse_load": [0.8, 0.7, 0.9],
    }, index=[33, 52, 71])
    cfg = {"slices": {"far_km": 800, "busy_load": 0.8}}
    table = slice_table(frame, {"model": [11, 22, 33]}, {"model": 1}, cfg).set_index("slice")
    assert table["n"].to_dict() == {"all": 3, "far": 2, "rain": 2, "busy": 2, "far_rain": 1}
    assert table.loc["far_rain", "mae_h"] == 1
