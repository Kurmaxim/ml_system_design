import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.train import _choose, fit_linear, quality_checks, train


def config():
    path = Path(__file__).resolve().parents[1] / "configs/config.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_choose_compares_with_current_best():
    assert _choose({"median": 3, "linear": 2.95, "boosting": 2.91}, 0.05) == "linear"
    assert _choose({"median": 3, "linear": 2.96, "boosting": 2.95}, 0.05) == "boosting"
    assert _choose({"median": 3, "linear": 2.96, "boosting": 2.96}, 0.05) == "median"


def test_quality_limits_include_equality():
    cfg = config()
    table = pd.DataFrame([
        dict(model="linear", slice="all", mae_h=3, under_h=1.5, coverage=0.87, width_h=12),
        dict(model="linear", slice="far", mae_h=3.3),
    ])
    checks = quality_checks(table, "linear", cfg)
    assert len(checks) == 5 and all(v is True for v in checks.values())
    table.loc[1, "mae_h"] = 3.31
    assert quality_checks(table, "linear", cfg) == {**checks, "far_mae": False}


def test_train_calibrates_separately_and_checks_both_versions(tmp_path, monkeypatch):
    cfg = config()
    cfg["training"].update(bootstrap_repeats=10, hgb={"max_iter": 1})
    monkeypatch.chdir(tmp_path)
    reports = tmp_path / "reports"
    reports.mkdir()

    def orders(start, delay=0):
        ids = np.arange(start, start + 6)
        km = np.arange(0, 1000, 180) + start
        return pd.DataFrame({
            "order_id": ids, "user_id": ids, "weather": "dry", "warehouse_load": 0.3,
            "distance_km": km, "duration_h": 10 + km / 50 + delay,
        })

    parts = {"train": orders(0), "valid": orders(10),
             "calibration": orders(20, delay=2), "test": orders(30)}
    assert fit_linear(parts["train"]).steps[0][1].mean_[0] == 450
    stable, compact, passed = train(parts, cfg, "data", "code")
    assert passed and compact.fast and not stable.fast
    assert np.isclose(stable.radius, 2) and compact.radius == stable.radius
    pred = pd.read_csv(reports / "test_predictions.csv")
    np.testing.assert_allclose(pred.linear, pred.compact)
    np.testing.assert_allclose(pred.linear, parts["test"].duration_h)
