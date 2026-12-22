"""По данным заказа возвращаю срок доставки и границы интервала."""
import argparse
import asyncio
from datetime import timedelta
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from src.bundle import Bundle, read_json, sha
from src.features import Store, vector


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    warehouse_id: str = Field(min_length=1)
    predicted_at: AwareDatetime
    distance_km: float = Field(ge=0, le=1000, strict=True)
    weather: Literal["dry", "rain"]

    @field_validator("predicted_at")
    @classmethod
    def check_utc(cls, value):
        if value.utcoffset() != timedelta(0):
            raise ValueError("Укажи время заказа в UTC")
        return value


def create_app(bundle, store, timeout_ms=20):
    app = FastAPI(title="Срок доставки", version=bundle.version)

    @app.get("/health/ready")
    async def ready():
        return {"version": bundle.version, "schema": bundle.info["schema"], "pid": os.getpid()}

    @app.post("/predict")
    async def predict(order: Order):
        try:
            load = await asyncio.wait_for(
                store.fetch(order.warehouse_id, order.predicted_at), timeout_ms / 1000
            )
        except TimeoutError:
            raise HTTPException(503, "feature_timeout") from None
        except ConnectionError:
            raise HTTPException(503, "feature_unavailable") from None
        # Если данных нет, нельзя считать, что склад пустой.
        if load is None:
            raise HTTPException(503, "missing_load")

        x = vector(order.distance_km, load, order.weather)
        return {"order_id": order.order_id, **bundle.result(x)}

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v1", "v2", "v3"])
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    events = Path("data/generated/events.csv")
    if args.version:
        folder = Path("artifacts") / args.version
    else:
        active = read_json("artifacts/active.json")
        folder = Path("artifacts") / active["version"]
        if sha(folder / "manifest.json") != active["manifest_sha256"]:
            raise ValueError("Описание модели изменилось после выбора версии")
        if sha(events) != active["events_sha256"]:
            raise ValueError("История склада отличается от той, на которой проверяли модель")
    timeout = read_json("configs/config.json")["service"]["timeout_ms"]
    app = create_app(Bundle(folder), Store.load(events), timeout)
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
