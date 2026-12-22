import asyncio
import json

import httpx
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.bundle import Bundle, save_bundle
from src.features import SCHEMA, Store, assemble, matrix
from src.service import create_app


AT = pd.Timestamp("2026-03-01 12:00:00", tz="UTC")
ORDER = {
    "order_id": "o1", "user_id": "u1", "warehouse_id": "w1",
    "predicted_at": AT.isoformat(), "distance_km": 200.0, "weather": "rain",
}


def predict(app, order=ORDER):
    async def send():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post("/predict", json=order)

    return asyncio.run(send())


def snapshot(event_s, received_s, load):
    return {
        "warehouse_id": "w1",
        "event_at": AT + pd.Timedelta(seconds=event_s),
        "ingested_at": AT + pd.Timedelta(seconds=received_s),
        "warehouse_load": load,
    }


@pytest.fixture
def model():
    x = [[0, 0, 0], [500, 0, 0], [0, 1, 0], [0, 0, 1]]
    return make_pipeline(StandardScaler(), LinearRegression()).fit(x, [10, 30, 18, 13])


@pytest.fixture
def bundle(tmp_path, model):
    return save_bundle(tmp_path, "v1", model, 2, "data1", "code1")


@pytest.mark.parametrize("event_s, received_s", [(-30, 120), (-30, 0), (0, -1)])
def test_history_uses_both_times(bundle, event_s, received_s):
    # Даже если запись пришла ровно в момент заказа, брать ее еще рано.
    old = snapshot(-120, -60, 0.25)
    extra = snapshot(event_s, received_s, 0.9)
    history = Store([extra, old])
    assert history.lookup("w1", AT) == 0.25
    response = predict(create_app(bundle, history))
    assert response.status_code == 200
    assert response.json()["prediction_h"] == pytest.approx(bundle.predict([200, 0.25, 1]))


@pytest.mark.parametrize("compact", [False, True])
def test_prediction_matches_offline(tmp_path, model, compact):
    bundle = save_bundle(tmp_path, "v2", model, 2, "data1", "code1", compact)
    store = Store([snapshot(-120, -60, 0.25), snapshot(-30, 120, 0.9)])
    orders = pd.DataFrame([{**ORDER, "predicted_at": AT}])
    x = matrix(assemble(orders, store))
    assert x.tolist() == [[200, 0.25, 1]]
    expected = model.predict(x)[0]
    app = create_app(bundle, store)
    first = predict(app)
    second = predict(app, dict(reversed(ORDER.items())))
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert first.json() == {
        "order_id": "o1", "version": "v2", "schema": SCHEMA, "data_id": "data1",
        "prediction_h": pytest.approx(expected),
        "lower_h": pytest.approx(expected - 2),
        "upper_h": pytest.approx(expected + 2),
    }


@pytest.mark.parametrize("field, value", [
    ("weather", "snow"), ("weather", None), ("distance_km", -1),
    ("distance_km", 1001), ("distance_km", "200"), ("warehouse_load", 0.5),
])
def test_invalid_order(bundle, field, value):
    order = ORDER.copy()
    if value is None:
        del order[field]
    else:
        order[field] = value
    response = predict(create_app(bundle, Store([])), order)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


def test_missing_load(bundle):
    response = predict(create_app(bundle, Store([snapshot(-30, 120, 0.9)])))
    assert response.status_code == 503
    assert response.json() == {"detail": "missing_load"}


def test_store_unavailable(bundle):
    class OfflineStore:
        async def fetch(self, warehouse, at):
            raise ConnectionError

    response = predict(create_app(bundle, OfflineStore()))
    assert response.status_code == 503
    assert response.json() == {"detail": "feature_unavailable"}


def test_store_timeout(bundle):
    class SlowStore:
        async def fetch(self, warehouse, at):
            await asyncio.sleep(0.1)
            return 0.5

    response = predict(create_app(bundle, SlowStore(), timeout_ms=1))
    assert response.status_code == 503
    assert response.json() == {"detail": "feature_timeout"}


def test_feature_order_changed(bundle):
    path = bundle.folder / "manifest.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["features"].reverse()
    path.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="порядок признаков"):
        Bundle(bundle.folder)


def test_corrupt_model(bundle):
    (bundle.folder / bundle.info["file"]).write_bytes(b"broken")
    with pytest.raises(ValueError, match="Повреждён комплект"):
        Bundle(bundle.folder)
