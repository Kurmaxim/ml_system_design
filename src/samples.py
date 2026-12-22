"""Разбиваю заказы по датам и проверяю, для каких дней уже можно считать ошибку."""
import pandas as pd


def closed_days(frame, end, hours):
    window_end = frame.predicted_at + pd.Timedelta(hours=hours)
    has_label = frame.duration_h.notna() & (frame.label_available_at <= end)
    ready = (window_end <= end) & has_label

    # День попадет в оценку, когда можно будет проверить все его заказы.
    closed = ready.groupby(frame.predicted_at.dt.date).transform("all")
    stats = {"raw": len(frame), "used": int(closed.sum()),
             "immature": int((~ready).sum()), "waiting_for_day": int((ready & ~closed).sum()),
             "excluded": int((~closed).sum()), "users": int(frame.user_id[closed].nunique())}
    return frame.loc[closed].copy(), stats


def split_orders(frame, cfg):
    if frame.groupby("user_id").split.nunique().max() > 1:
        raise ValueError("Нашлось пересечение выборок. Один покупатель попал в разные периоды")
    if frame.order_id.duplicated().any():
        raise ValueError("Номер заказа встречается больше одного раза")
    start = pd.Timestamp(cfg["data"]["start"], tz="UTC")
    parts, rows = {}, []
    for name, days in cfg["data"]["period_days"].items():
        end = start + pd.Timedelta(days=days)
        part = frame.loc[frame.split == name]
        if part.empty or not part.predicted_at.between(start, end, inclusive="left").all():
            raise ValueError("Нет заказов или не совпадают даты для периода " + name)
        mature, counts = closed_days(part, end, cfg["maturity_hours"])
        # Здесь нужны все заказы, даже если мы еще не знаем, когда их доставили.
        parts[name] = part if name == "replay" else mature
        rows.append({"period": name, "start": start, "end": end, **counts})
        start = end
    return parts, pd.DataFrame(rows), start
