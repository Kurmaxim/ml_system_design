"""Здесь считаю, на сколько часов модель ошиблась и как часто занизила срок."""
from math import ceil

import numpy as np
import pandas as pd


def p95(values):
    return float(np.quantile(values, 0.95, method="inverted_cdf"))


def _residuals(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if y.ndim != 1 or y.shape != pred.shape or not len(y):
        raise ValueError("Нужны заказы с фактическим сроком и прогнозом для каждого")
    if not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("В одном из сроков или прогнозов стоит NaN или бесконечность")
    return y - pred


def metrics(y, pred, radius=None):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    diff = _residuals(y, pred)
    # Если заказ приехал позже, разница будет со знаком плюс.
    late = diff[diff > 0]
    result = {
        "n": len(y),
        "mae_h": float(np.abs(diff).mean()),
        "under_count": len(late),
        "under_rate": len(late) / len(y),
        "under_h": float(late.sum() / len(y)),
        "under_cond_h": float(late.mean()) if len(late) else None,
    }
    if radius is not None:
        if not np.isfinite(radius) or radius < 0:
            raise ValueError("Радиус интервала должен быть конечным числом от нуля и выше")
        lower = np.clip(pred - radius, 1, 168)
        upper = np.clip(pred + radius, 1, 168)
        covered = int(((lower <= y) & (y <= upper)).sum())
        result.update(covered=covered, coverage=covered / len(y),
                      width_h=float((upper - lower).mean()))
    return result


def conformal_radius(y, pred, level=0.9):
    """Здесь подбираю, сколько часов прибавить к прогнозу и сколько от него отнять."""
    if not 0 < level <= 1:
        raise ValueError("Уровень покрытия должен быть больше нуля и не больше единицы")
    errors = np.abs(_residuals(y, pred))
    k = min(len(errors), ceil((len(errors) + 1) * level))
    return float(np.sort(errors)[k - 1])


def paired_bootstrap(users, y, base, pred, repeats=2000, seed=2026):
    """Проверяю, как меняется разница между моделями на разных наборах покупателей."""
    change = np.abs(_residuals(y, pred)) - np.abs(_residuals(y, base))
    users = np.asarray(users)
    if users.shape != change.shape or pd.isna(users).any() or repeats < 1:
        raise ValueError("Проверь номера покупателей и число повторов")

    # Если покупатель попался дважды, оба раза беру все его заказы.
    grouped = pd.Series(change).groupby(users, sort=False)
    counts = grouped.size().to_numpy()
    sums = grouped.sum().to_numpy()
    n_users = len(counts)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(repeats):
        selected = rng.integers(n_users, size=n_users)
        samples.append(sums[selected].sum() / counts[selected].sum())
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "delta_h": float(change.mean()), "low_h": float(low), "high_h": float(high),
        "n_users": n_users, "repeats": repeats,
    }


def slice_table(frame, predictions, radii, cfg):
    y = frame["duration_h"].to_numpy()
    far = frame["distance_km"].to_numpy() >= cfg["slices"]["far_km"]
    rain = frame["weather"].to_numpy() == "rain"
    groups = {
        "all": np.ones(len(frame), dtype=bool),
        "far": far,
        "rain": rain,
        "busy": frame["warehouse_load"].to_numpy() >= cfg["slices"]["busy_load"],
        "far_rain": far & rain,
    }
    rows = []
    for model, pred in predictions.items():
        pred = np.asarray(pred)
        for name, mask in groups.items():
            row = {"model": model, "slice": name, "n": 0}
            if mask.any():
                row.update(metrics(y[mask], pred[mask], radii[model]))
            rows.append(row)
    return pd.DataFrame(rows)
