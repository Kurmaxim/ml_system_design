"""Здесь я задаю, как расстояние, погода и загрузка склада влияют на срок."""

import numpy as np
import pandas as pd


def generate(cfg):
    rng = np.random.default_rng(cfg["seed"])
    data = cfg["data"]
    if data["distance_distribution"] != "uniform" or data["load_distribution"] != "uniform":
        raise ValueError("Для расстояния и загрузки склада укажи uniform в настройках")
    start = pd.Timestamp(data["start"], tz="UTC")
    per_day = data["orders_per_day"]
    step = pd.Timedelta(days=1) / per_day
    orders = []
    events = []

    for split, days in data["period_days"].items():
        n = days * per_day
        index = np.arange(n)
        day = index // per_day + 1
        predicted = pd.date_range(start + step / 2, periods=n, freq=step)
        # У одного покупателя может быть два заказа в соседние дни.
        users = (day - 1) // 2 * per_day + index % per_day
        warehouses = [f"w{i:02d}" for i in rng.integers(0, data["warehouses"], n)]

        u = rng.random(n)
        # С этого дня чаще попадаются дальние адреса.
        if split == "replay":
            u[day >= data["drift_day"]] **= data["drift_power"]
        low, high = data["distance_km"]
        distance = low + (high - low) * u
        load = rng.uniform(*data["warehouse_load"], size=n)
        rain = rng.random(n) < data["rain_p"]
        noise = rng.normal(0, data["noise_std_h"], n)
        duration = 12 + 0.04 * distance + 18 * load + 6 * rain + noise
        duration = np.clip(duration, 1, 168)
        delivered = predicted + pd.to_timedelta(duration, unit="h")

        orders.append(pd.DataFrame({
            "order_id": [f"{split}-o{i:06d}" for i in index],
            "user_id": [f"{split}-u{i:06d}" for i in users],
            "warehouse_id": warehouses,
            "split": split,
            "day": day,
            "predicted_at": predicted,
            "distance_km": distance,
            "weather": np.where(rain, "rain", "dry"),
            "duration_h": duration,
            "delivered_at": delivered,
            "label_available_at": delivered + pd.to_timedelta(rng.integers(0, 3601, n), unit="s"),
        }))
        events.append(pd.DataFrame({
            "event_id": [f"{split}-e{i:06d}" for i in index],
            "warehouse_id": warehouses,
            "event_at": predicted - pd.Timedelta(minutes=2),
            "ingested_at": predicted - pd.Timedelta(minutes=1),
            "warehouse_load": load,
        }))
        start += pd.Timedelta(days=days)

    orders = pd.concat(orders, ignore_index=True)
    # Склад уже обновил данные, но сервис получит их через две минуты после заказа.
    late = orders[rng.random(len(orders)) < data["late_p"]]
    events.append(pd.DataFrame({
        "event_id": "late-" + late["order_id"],
        "warehouse_id": late["warehouse_id"],
        "event_at": late["predicted_at"] - pd.Timedelta(seconds=30),
        "ingested_at": late["predicted_at"] + pd.Timedelta(minutes=2),
        "warehouse_load": rng.uniform(*data["warehouse_load"], size=len(late)),
    }))
    events = pd.concat(events, ignore_index=True).sort_values("event_at", ignore_index=True)
    return orders, events
