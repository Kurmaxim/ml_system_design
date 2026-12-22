"""Добавляю новые заказы и проверяю, стала ли модель точнее."""
import hashlib

import pandas as pd

from src.benchmark import benchmark
from src.bundle import save_bundle
from src.features import matrix
from src.samples import closed_days
from src.train import calibrate, fit_linear, predict_orders, quality_checks, save_scores


def split_update(parts, invalid_days, cfg):
    frame = parts["replay"]
    start = frame.predicted_at.min().normalize()
    ends = {
        "train": cfg["update"]["train_end_day"],
        "calibration": cfg["update"]["calibration_end_day"],
        "check": cfg["data"]["period_days"]["replay"],
    }
    groups = {}
    windows = []
    first = 1
    for role, last in ends.items():
        end = start + pd.Timedelta(days=last)
        batch = frame[frame.day.between(first, last)]
        good = batch[~batch.day.isin(invalid_days)]
        groups[role], counts = closed_days(good, end, cfg["maturity_hours"])
        windows.append({
            "role": role, "first": first, "last": last, "as_of": end.isoformat(),
            "quarantined": len(batch) - len(good), **counts
        })
        first = last + 1

    groups["train"] = pd.concat([parts["train"], groups["train"]])
    seen = set()
    for part in groups.values():
        users = set(part.user_id)
        if seen & users:
            raise ValueError("Заказы одного покупателя попали в разные выборки")
        seen.update(users)
    return groups, windows


def update(parts, active, log, cfg, data_id, code_id):
    # Если в этот день терялись данные склада, я исключаю его целиком.
    invalid = sorted(log.loc[log.missing == 1, "day"].unique().tolist())
    groups, windows = split_update(parts, invalid, cfg)
    train = groups["train"]
    cal = groups["calibration"]
    check = groups["check"]
    settings = cfg["training"]

    model = fit_linear(train)
    radius = calibrate(model, matrix(cal), cal.duration_h, settings["target_coverage"])
    ids = [data_id, *train.order_id, "calibration", *cal.order_id]
    update_id = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    candidate = save_bundle("artifacts", "v3", model, radius, update_id, code_id)

    # Для обеих версий беру одни и те же заказы из последнего периода.
    x = matrix(check)
    preds = {}
    radii = {}
    for bundle in (active, candidate):
        preds[bundle.version] = predict_orders(bundle, x)
        radii[bundle.version] = bundle.radius
    table = save_scores(check, preds, radii, cfg, "update")
    scores = table[table.slice == "all"].set_index("model").mae_h
    gain = float(scores[active.version] - scores["v3"])

    speed, raw = benchmark(candidate, check, cfg)
    checks = quality_checks(table, "v3", cfg)
    checks["gain"] = gain >= settings["improvement_h"]
    checks["service"] = speed["passed"]
    report = {
        "active": active.version, "candidate": candidate.version, "windows": windows,
        "excluded_days": invalid, "n_train": len(train), "data_id": update_id,
        "radius_h": radius, "gain_h": gain, "checks": checks,
        "decision": "stage_shadow" if all(checks.values()) else "keep_active"
    }
    return report, speed, raw
