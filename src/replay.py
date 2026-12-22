"""Здесь проверяю, что произойдет, если новая версия начнет давать ошибки."""
import hashlib

import numpy as np
import pandas as pd

from src.bundle import Bundle, sha
from src.evaluate import p95
from src.features import vector


def in_canary(user_id, share):
    # При повторном заказе покупатель должен остаться в той же группе.
    key = hashlib.sha256(str(user_id).encode()).digest()[:8]
    return int.from_bytes(key, "big") / 2**64 < share


def stats(log):
    n = len(log)
    if n == 0:
        return 0, 0, None, None
    errors = int(log.error.sum())
    return n, errors, errors / n, p95(log.latency_ms)


def restore(stable, expected_sha):
    # Перед откатом проверяю, что файлы старой версии никто не менял.
    if sha(stable.folder / "manifest.json") != expected_sha:
        raise ValueError("Файл с описанием старой версии изменился. Проверь манифест перед откатом")
    restored = Bundle(stable.folder)
    if restored.info != stable.info:
        raise ValueError("При откате загрузилась модель с другими настройками")
    return restored


def run_day(orders, store, stable, candidate, stage, plan):
    rows = []
    candidate_count = 0
    ms = plan["simulated_ms"]
    for i, order in enumerate(orders.to_dict("records")):
        day = order["day"]
        use_candidate = stage == "production"
        if stage == "canary":
            use_candidate = in_canary(order["user_id"], plan["share"])
        bundle = stable
        if use_candidate:
            bundle = candidate
            candidate_count += 1
        simulate_failure = use_candidate and day in plan["technical_days"]
        load = store.lookup(order["warehouse_id"], order["predicted_at"])
        if day == plan["broken_day"] and i < plan["missing_count"]:
            load = None

        row = dict(order, stage=stage, warehouse_load=load, served_version=bundle.version,
                   schema=bundle.info["schema"], data_id=bundle.info["data_id"],
                   code_id=bundle.info["code_id"], prediction_h=np.nan, lower_h=np.nan,
                   upper_h=np.nan, shadow_version=None, shadow_prediction_h=np.nan,
                   shadow_abs_diff_h=np.nan, missing=int(load is None))
        if load is None:
            row.update(error=1, reason="missing_load", latency_ms=ms["missing"])
        elif simulate_failure and candidate_count % plan["failure_every"] == 0:
            row.update(error=1, reason="technical_failure", latency_ms=ms["failure"])
        else:
            x = vector(order["distance_km"], load, order["weather"])
            result = bundle.result(x)
            row.update(error=0, reason="ok", latency_ms=ms[bundle.version])
            for field in ("prediction_h", "lower_h", "upper_h"):
                row[field] = result[field]
            if stage == "shadow":
                # Здесь новая версия считает срок только для сравнения. Покупатель видит ответ старой.
                shadow = candidate.result(x)["prediction_h"]
                row.update(shadow_version=candidate.version, shadow_prediction_h=shadow,
                           shadow_abs_diff_h=abs(shadow - result["prediction_h"]))
        rows.append(row)
    return pd.DataFrame(rows)


def replay(orders, store, stable, candidate, cfg, eligible=True):
    plan, service = cfg["rollout"], cfg["service"]
    manifests = {b.version: sha(b.folder / "manifest.json") for b in (stable, candidate)}
    active = stable
    stage = "shadow"
    error_days = slow_days = passed = shadow_days = 0
    transitions, logs = [], []
    # Фактический срок появится позже, поэтому в запрос его не добавляю.
    inputs = ["day", "order_id", "user_id", "predicted_at", "warehouse_id", "distance_km", "weather"]
    stream = orders[inputs].sort_values(["predicted_at", "order_id"])
    for day, group in stream.groupby("day"):
        if transitions and day != transitions[-1]["day"] + 1:
            error_days = slow_days = passed = shadow_days = 0
        log = run_day(group, store, active, candidate, stage, plan)
        logs.append(log)
        total, total_errors, total_rate, total_p95 = stats(log)
        n, errors, rate, latency = stats(log[log.served_version == candidate.version])
        diff = log.shadow_abs_diff_h.dropna()
        shadow_n = len(diff)
        max_diff = float(diff.max()) if shadow_n else None
        previous = stage
        rollback_sha = None

        if stage == "shadow":
            if not eligible:
                stage, action, reason = "stable", "blocked", "not_eligible"
            elif shadow_n < plan["min_candidates"]:
                shadow_days = 0
                action, reason = "hold", "small_shadow"
            elif shadow_n != total or max_diff > service["parity_atol_h"]:
                stage, action, reason = "stable", "blocked", "shadow_mismatch"
            else:
                shadow_days += 1
                action, reason = "hold", "shadow_ok"
                if shadow_days >= plan["shadow_days"]:
                    stage, action = "canary", "start_canary"
        elif stage == "stable":
            error_days = slow_days = passed = 0
            action, reason = "serve", "stable"
            if total_rate > service["error_limit"] or total_p95 > service["budget_ms"]:
                action, reason = "hold", "stable_incident"
            elif transitions[-1]["action"] in ("rollback", "hold"):
                action, reason = "recover", "stable_ok"
        elif n < plan["min_candidates"]:
            # Запросов пока мало. Даже без ошибок рано расширять группу.
            error_days = slow_days = passed = 0
            action, reason = "hold", "small_sample"
        else:
            error_days = error_days + 1 if rate > service["error_limit"] else 0
            slow_days = slow_days + 1 if latency > service["budget_ms"] else 0
            passed = 0 if error_days or slow_days else passed + 1
            action = "hold" if stage == "canary" else "serve"
            reason = "ok"
            if error_days:
                reason = "errors"
            elif slow_days:
                reason = "latency"

            if max(error_days, slow_days) >= plan["bad_windows"]:
                rollback_sha = manifests[stable.version]
                active = restore(stable, rollback_sha)
                stage, action = "stable", "rollback"
                reason = "errors" if error_days >= plan["bad_windows"] else "latency"
            elif stage == "canary" and passed >= plan["pass_windows"]:
                active, stage, action = candidate, "production", "promote"

        transitions.append({
            "day": int(day), "stage": previous, "next_stage": stage, "action": action,
            "reason": reason, "n": total, "errors": total_errors,
            "error_rate": total_rate, "p95_ms": total_p95,
            "stable_n": total - n, "candidate_n": n, "candidate_errors": errors,
            "candidate_error_rate": rate, "candidate_p95_ms": latency,
            "error_streak": error_days, "latency_streak": slow_days, "success_streak": passed,
            "shadow_n": shadow_n, "shadow_max_abs_diff_h": max_diff,
            "stable_version": stable.version, "candidate_version": candidate.version,
            "active_version": active.version, "schema": active.info["schema"],
            "data_id": active.info["data_id"], "code_id": active.info["code_id"],
            "manifest_sha256": manifests[active.version], "rollback_manifest_sha256": rollback_sha,
        })
    return pd.concat(logs, ignore_index=True), transitions, active
