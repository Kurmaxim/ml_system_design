"""Сбой видно сразу, а ошибку в часах можно посчитать только после доставки."""
import numpy as np
import pandas as pd

from src.evaluate import p95


def psi(reference, current, bins=10):
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if not isinstance(bins, (int, np.integer)) or bins < 2:
        raise ValueError("Для сравнения нужно хотя бы две группы по расстоянию")
    for values in (ref, cur):
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError("Для PSI нужны расстояния без пропусков и бесконечных значений")

    # Границы групп беру из обучения и оставляю такими же для новых заказов.
    cuts = np.unique(np.quantile(ref, np.arange(1, bins) / bins))
    edges = np.r_[-np.inf, cuts, np.inf]
    p = np.histogram(ref, edges)[0] + 0.5
    q = np.histogram(cur, edges)[0] + 0.5
    p /= p.sum()
    q /= q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def immediate(log, reference, cfg):
    rules = cfg["monitor"]
    service = cfg["service"]
    daily, alerts = [], []
    active = set()
    previous = None
    streak = 0
    for day, group in log.groupby("day", sort=True):
        if previous is not None and day != previous + 1:
            streak = 0
            active.clear()
        previous = day
        n = len(group)
        errors = int(group["error"].sum())
        bad_rows = (group.missing == 1) | ~np.isfinite(group.distance_km)
        missing = int(bad_rows.sum())
        error_rate = errors / n
        missing_rate = missing / n
        latency = p95(group.latency_ms)
        broken = missing_rate > rules["missing_limit"]
        shift = np.nan
        if n >= rules["min_samples"] and not broken:
            shift = psi(reference["distance_km"], group["distance_km"], rules["bins"])
        streak = streak + 1 if shift >= rules["psi_limit"] else 0
        drift = streak >= rules["confirm_days"]
        daily.append([day, n, errors, error_rate, latency, missing, missing_rate, shift, streak, drift])

        # Если ошибка тянется со вчерашнего дня, еще одно уведомление не нужно.
        signals = {}
        if broken:
            signals["data_quality"] = (missing_rate, "Проверить, для каких заказов склад не прислал данные")
        if error_rate > service["error_limit"]:
            signals["errors"] = (error_rate, "Посмотреть, какая версия чаще дает ошибку и есть ли у нее данные склада")
        if latency > service["budget_ms"]:
            signals["latency"] = (latency, "Сравнить, сколько ждем склад и сколько времени уходит на прогноз")
        if drift:
            signals["drift"] = (shift, "Проверить, стало ли больше дальних заказов, а после доставки сравнить ошибки")
        for kind, (value, action) in signals.items():
            if kind not in active:
                alerts.append([day, kind, n, value, action])
        active = set(signals)

    columns = ["day", "n", "errors", "error_rate", "p95_ms", "missing", "missing_rate",
               "psi", "streak", "drift"]
    return (pd.DataFrame(daily, columns=columns),
            pd.DataFrame(alerts, columns=["day", "kind", "n", "value", "action"]))


def delayed(log, orders, as_of, maturity_hours=169):
    snapshot = pd.to_datetime(as_of, utc=True)
    horizon = pd.Timedelta(hours=maturity_hours)
    labels = orders[["order_id", "duration_h", "label_available_at"]]
    data = log.merge(labels, on="order_id", how="left", validate="one_to_one")
    data["predicted_at"] = pd.to_datetime(data["predicted_at"], utc=True, format="mixed")
    received = pd.to_datetime(data["label_available_at"], utc=True, format="mixed")
    if data["predicted_at"].isna().any() or (data["predicted_at"] > snapshot).any():
        raise ValueError("Время прогноза пропущено или стоит позже даты отчета")
    data["known"] = (received <= snapshot) & data["duration_h"].notna()

    rows = []
    for date, group in data.groupby(data["predicted_at"].dt.date):
        n = len(group)
        known = int(group["known"].sum())
        count = 0
        mae = under = coverage = width = np.nan
        # Даже если все уже приехало, жду семь суток и еще час с последнего заказа дня.
        if group["predicted_at"].max() + horizon > snapshot:
            status = "immature"
        elif known < n:
            status = "incomplete"
        else:
            status = "ready"
            scored = group[group.error == 0]
            count = len(scored)
            if count:
                y = scored.duration_h
                diff = y - scored.prediction_h
                mae = diff.abs().mean()
                under = diff.clip(lower=0).mean()
                coverage = y.between(scored.lower_h, scored.upper_h).mean()
                width = (scored.upper_h - scored.lower_h).mean()
        rows.append([group["day"].iloc[0], date.isoformat(), n, known, known / n, status,
                     count, mae, under, coverage, width])

    columns = ["day", "cohort", "n", "known", "coverage_labels", "status", "n_scored",
               "mae_h", "under_h", "coverage90", "width_h"]
    return pd.DataFrame(rows, columns=columns)
