import json
from pathlib import Path

import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.generate import generate
from src.bundle import save_bundle, sha
from src.features import Store
from src.replay import replay


@pytest.fixture
def case(tmp_path):
    path = Path(__file__).resolve().parents[1] / "configs" / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["data"]["period_days"] = {"replay": 6}
    orders, events = generate(cfg)
    orders = orders.drop(columns=["duration_h", "label_available_at", "delivered_at"])
    store = Store(events.to_dict("records"))
    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit([[0, 0, 0], [1000, 1, 1]], [12, 76])
    v1 = save_bundle(tmp_path, "v1", model, 5, "old", "code1", compact=True)
    v2 = save_bundle(tmp_path, "v2", model, 5, "new", "code2", compact=True)
    return orders, store, v1, v2, cfg


def test_rollback_restores_service_and_manifest(case):
    _, _, stable, _, cfg = case
    log, days, active = replay(*case)
    json.dumps(days, allow_nan=False)
    assert days[0]["shadow_n"] == days[0]["n"] and days[0]["candidate_n"] == 0
    assert days[0]["shadow_max_abs_diff_h"] <= cfg["service"]["parity_atol_h"]
    assert set(log.loc[log.day == 1, "served_version"]) == {"v1"}
    for day in days[2:4]:
        assert day["candidate_n"] >= 30
        assert day["candidate_errors"] == day["candidate_n"] // 6
    routings = log[log.day.isin([3, 4])].pivot(index="user_id", columns="day", values="served_version")
    assert (routings[3] == routings[4]).all()
    assert [day["error_streak"] for day in days[2:4]] == [1, 2]
    assert days[3]["action"] == "rollback" and days[3]["reason"] == "errors"
    assert days[3]["rollback_manifest_sha256"] == sha(stable.folder / "manifest.json")
    assert active is not stable and active.info == stable.info
    assert active.result([100, 0.2, 1]) == stable.result([100, 0.2, 1])
    assert days[4]["action"] == "recover" and days[4]["errors"] == 0
    restored = log[log.day == 5]
    assert (restored.served_version == "v1").all() and (restored.data_id == "old").all()
    assert (restored.code_id == "code1").all() and restored.prediction_h.notna().all()
    broken = log[log.missing == 1]
    assert len(broken) == 30 and (broken.day == 6).all()
    assert broken.prediction_h.isna().all() and (broken.error == 1).all()


def test_latency_rollback_and_small_sample(case):
    orders, store, v1, v2, cfg = case
    cfg["rollout"].update(technical_days=[], share=1, broken_day=99)
    cfg["rollout"]["simulated_ms"]["v2"] = 101
    small = orders[orders.day == 3].head(29)
    stream = pd.concat([orders[orders.day != 3], small])
    _, days, active = replay(stream, store, v1, v2, cfg)
    assert [day["latency_streak"] for day in days[1:5]] == [1, 0, 1, 2]
    assert days[2]["reason"] == "small_sample"
    assert days[4]["action"] == "rollback" and days[4]["reason"] == "latency"
    assert active.version == "v1" and days[4]["candidate_errors"] == 0


def test_four_clean_windows_and_no_release_without_approval(case):
    _, _, _, candidate, cfg = case
    cfg["rollout"].update(technical_days=[], broken_day=99)
    cfg["rollout"]["simulated_ms"]["v2"] = 100
    _, days, active = replay(*case)
    assert days[4]["action"] == "promote" and days[4]["success_streak"] == 4
    assert active.version == "v2" and days[5]["stable_n"] == 0
    log, days, active = replay(*case, eligible=False)
    assert days[0]["reason"] == "not_eligible"
    assert set(log.served_version) == {active.version} == {"v1"}
    candidate.bias += 1
    log, days, active = replay(*case)
    assert days[0]["reason"] == "shadow_mismatch"
    assert set(log.served_version) == {active.version} == {"v1"}


def test_rollback_rejects_modified_manifest(case, monkeypatch):
    _, _, stable, candidate, _ = case
    path = stable.folder / "manifest.json"
    original = candidate.result

    def change_file(x):
        path.write_bytes(path.read_bytes() + b" ")
        monkeypatch.setattr(candidate, "result", original)
        return original(x)

    monkeypatch.setattr(candidate, "result", change_file)
    with pytest.raises(ValueError, match="манифест"):
        replay(*case)
