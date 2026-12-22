"""Сначала выбираю модель по валидации, а потом проверяю ее на тесте."""
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.bundle import save_bundle, write_json
from src.evaluate import conformal_radius, metrics, paired_bootstrap, slice_table
from src.features import matrix


def _linear():
    return make_pipeline(StandardScaler(), LinearRegression())


def fit_linear(frame):
    return _linear().fit(matrix(frame), frame.duration_h)


def quality_checks(table, name, cfg):
    limits = cfg["training"]
    rows = table[table.model == name].set_index("slice")
    total = rows.loc["all"]
    return {
        "mae": bool(total.mae_h <= limits["mae_max_h"]),
        "under": bool(total.under_h <= limits["under_max_h"]),
        "far_mae": bool(rows.loc["far", "mae_h"] <= limits["far_mae_max_h"]),
        "coverage": bool(total.coverage >= limits["min_coverage"]),
        "width": bool(total.width_h <= limits["max_width_h"]),
    }


def _choose(scores, margin):
    best = "median"
    for name in ("linear", "boosting"):
        if scores[name] <= scores[best] - margin:
            best = name
    return best


def compare_models(train, valid, cfg):
    settings = cfg["training"]
    models = {
        "median": DummyRegressor(strategy="median"),
        "linear": _linear(),
        "boosting": HistGradientBoostingRegressor(random_state=cfg["seed"], **settings["hgb"]),
    }
    x_train = matrix(train)
    x_valid = matrix(valid)
    rows = []
    for name, model in models.items():
        start = perf_counter()
        model.fit(x_train, train.duration_h)
        fit_ms = (perf_counter() - start) * 1000
        pred = np.clip(model.predict(x_valid), 1, 168)
        rows.append({"model": name, "fit_ms": fit_ms, **metrics(valid.duration_h, pred)})

    table = pd.DataFrame(rows)
    table.to_csv("reports/ladder.csv", index=False)
    scores = table.set_index("model").mae_h.to_dict()
    margin = settings["improvement_h"]
    selected = _choose(scores, margin)
    write_json("reports/selection.json", {
        "selected": selected, "improvement_h": margin, "valid_mae_h": scores
    })
    return models, selected


def calibrate(model, x, y, level):
    pred = np.clip(model.predict(x), 1, 168)
    return conformal_radius(y, pred, level)


def predict_orders(bundle, x):
    # Передаю заказы по одному, как при оформлении покупки.
    return np.array([bundle.predict(row) for row in x])


def save_scores(frame, predictions, radii, cfg, prefix):
    orders = frame[["order_id", "user_id", "duration_h"]].assign(**predictions)
    table = slice_table(frame, predictions, radii, cfg)
    orders.to_csv(f"reports/{prefix}_predictions.csv", index=False)
    path = "reports/slices.csv" if prefix == "test" else "reports/update_slices.csv"
    table.to_csv(path, index=False)
    return table


def train(parts, cfg, data_id, code_id):
    settings = cfg["training"]
    models, selected = compare_models(parts["train"], parts["valid"], cfg)
    if selected != "linear":
        raise ValueError("Для упрощенного расчета нужна линейная модель")

    # Для настройки интервала у меня есть отдельные заказы. Тест беру позже.
    cal = parts["calibration"]
    x_cal = matrix(cal)
    radii = {}
    for name, model in models.items():
        radii[name] = calibrate(model, x_cal, cal.duration_h, settings["target_coverage"])

    model = models[selected]
    radius = radii[selected]
    radii["compact"] = radius
    stable = save_bundle("artifacts", "v1", model, radius, data_id, code_id)
    compact = save_bundle("artifacts", "v2", model, radius, data_id, code_id, compact=True)

    test = parts["test"]
    x = matrix(test)
    preds = {
        "median": np.clip(models["median"].predict(x), 1, 168),
        selected: predict_orders(stable, x),
        "boosting": np.clip(models["boosting"].predict(x), 1, 168),
        "compact": predict_orders(compact, x),
    }
    table = save_scores(test, preds, radii, cfg, "test")
    bootstrap = paired_bootstrap(test.user_id, test.duration_h, preds["median"], preds[selected],
                                 repeats=settings["bootstrap_repeats"], seed=cfg["seed"])

    # Проверяю, что после пересчета весов сроки не изменились.
    max_diff = float(np.abs(preds[selected] - preds["compact"]).max())
    checks = quality_checks(table, selected, cfg)
    checks["compact_quality"] = all(quality_checks(table, "compact", cfg).values())
    checks["parity"] = max_diff <= cfg["service"]["parity_atol_h"]
    passed = all(checks.values())
    write_json("reports/offline.json", {
        "selected": selected, "bootstrap": bootstrap, "checks": checks, "radius_h": radius,
        "radii_h": radii, "max_abs_h": max_diff, "passed": passed
    })
    return stable, compact, passed
