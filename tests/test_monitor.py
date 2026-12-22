import numpy as np
import pandas as pd
import pytest

from src.monitor import delayed, immediate, psi


def test_psi_uses_reference_bins():
    ref = [0, 1, 2, 3]
    assert psi(ref, ref) == 0
    assert psi(ref, [10, 11, 12, 13], 2) == pytest.approx(0.4 * np.log(9))


def test_broken_input_breaks_drift_streak():
    cfg = {
        "monitor": {"psi_limit": 0.15, "bins": 2, "min_samples": 10,
                    "confirm_days": 2, "missing_limit": 0},
        "service": {"budget_ms": 100, "error_limit": 0.01},
    }
    ref = pd.DataFrame({"distance_km": range(100)})
    log = pd.DataFrame({"day": np.repeat([1, 2, 3, 4, 5, 7], 10), "distance_km": 800,
                        "latency_ms": 30, "error": 0, "missing": 0})
    log.loc[10, ["missing", "error", "latency_ms"]] = [1, 1, 180]
    daily, alerts = immediate(log, ref, cfg)
    assert daily.streak.tolist() == [1, 0, 1, 2, 3, 1]
    assert set(alerts.loc[alerts.day == 2, "kind"]) == {"data_quality", "errors", "latency"}
    assert alerts.loc[alerts.kind == "drift", "day"].tolist() == [4]


def test_maturity_of_last_order_and_label_delivery():
    log = pd.DataFrame({
        "order_id": [1, 2, 3], "day": 1,
        "predicted_at": ["2026-01-01 00:00", "2026-01-01 01:00", "2026-01-01 02:00"],
        "error": [0, 0, 1], "prediction_h": [11, 17, np.nan],
        "lower_h": [10, 15, np.nan], "upper_h": [12, 19, np.nan],
    })
    labels = pd.DataFrame({
        "order_id": [1, 2, 3], "duration_h": [14, 16, 10],
        "label_available_at": ["2026-01-01 15:00", "2026-01-01 18:00", "2026-01-01 13:00"],
    })
    early = delayed(log, labels, "2026-01-08 02:59").iloc[0]
    assert early.status == "immature" and early.known == 3 and early.n_scored == 0
    partial = delayed(log, labels.iloc[:2], "2026-01-08 03:00").iloc[0]
    assert partial.status == "incomplete" and np.isnan(partial.mae_h)
    assert partial.coverage_labels == pytest.approx(2 / 3)
    ready = delayed(log, labels, "2026-01-08 03:00").iloc[0]
    assert ready.status == "ready" and ready.n == 3 and ready.n_scored == 2
    assert ready.mae_h == 2 and ready.under_h == 1.5
    assert ready.coverage90 == 0.5 and ready.width_h == 3
