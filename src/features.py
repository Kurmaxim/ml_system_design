"""Тут собираю признаки для обучения и для ответа на один заказ."""
import csv
from bisect import bisect_left
from datetime import datetime

FEATURES = ["distance_km", "warehouse_load", "rain"]
SCHEMA = "delivery-1"


def vector(distance_km, warehouse_load, weather):
    if weather not in ("dry", "rain"):
        raise ValueError("Для погоды подходят только dry и rain")
    if not 0 <= distance_km <= 1000 or not 0 <= warehouse_load <= 1:
        raise ValueError("Расстояние должно быть от 0 до 1000 км, а загрузка склада от 0 до 1")
    return [float(distance_km), float(warehouse_load), float(weather == "rain")]


class Store:
    def __init__(self, events):
        self.rows = {}
        for e in events:
            event, received = e["event_at"], e["ingested_at"]
            if isinstance(event, str):
                event = datetime.fromisoformat(event)
                received = datetime.fromisoformat(received)
            self.rows.setdefault(e["warehouse_id"], []).append(
                (event, received, float(e["warehouse_load"]))
            )
        for history in self.rows.values():
            history.sort()

    @classmethod
    def load(cls, path):
        with path.open(encoding="utf-8", newline="") as f:
            return cls(csv.DictReader(f))

    def lookup(self, warehouse, at):
        history = self.rows.get(warehouse, [])
        # Смотрю еще и на время получения. Новая запись могла прийти уже после покупки.
        stop = bisect_left(history, at, key=lambda row: row[0])
        for i in range(stop - 1, -1, -1):
            _, received, value = history[i]
            if received < at:
                return value if 0 <= value <= 1 else None
        return None

    async def fetch(self, warehouse, at):
        return self.lookup(warehouse, at)


def assemble(orders, store):
    frame = orders.copy()
    frame["warehouse_load"] = [
        store.lookup(r.warehouse_id, r.predicted_at) for r in orders.itertuples()
    ]
    if frame["warehouse_load"].isna().any():
        raise ValueError("Для одного из заказов не нашлось данных о загрузке склада")
    return frame


def matrix(frame):
    import numpy as np
    rows = zip(frame.distance_km, frame.warehouse_load, frame.weather)
    return np.array([vector(km, load, weather) for km, load, weather in rows])
