"""Собираю таблицы из тех же файлов, по которым проверял модели."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.bundle import read_json


def number(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def table(title, data, columns):
    # В самих CSV названия и числа остаются как есть.
    frame = data[list(columns)].copy()
    for name in frame.select_dtypes(include="float"):
        frame[name] = frame[name].map(lambda x: number(x) if pd.notna(x) else "нет данных")
    lines = ["## " + title, "", "| " + " | ".join(columns.values()) + " |"]
    lines.append("|" + "---|" * len(columns))
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


def quality_by_period(cohorts, drift_day):
    ready = cohorts[cohorts.status == "ready"]
    rows = []
    for shifted, days in ready.groupby(ready.day >= drift_day):
        scored = days[days.n_scored > 0]
        if scored.empty:
            continue
        # В день сбоя прогноз получили не все. Поэтому учитываю, сколько прогнозов было за день.
        rows.append({
            "period": "Дальних заказов стало больше" if shifted else "Обычные заказы",
            "days": len(days), "orders": days.n.sum(), "scored": scored.n_scored.sum(),
            "mae": np.average(scored.mae_h, weights=scored.n_scored),
            "coverage": 100 * np.average(scored.coverage90, weights=scored.n_scored),
        })
    return pd.DataFrame(rows)


def summary(cfg, transitions, daily, cohorts):
    valid = pd.read_csv("reports/ladder.csv")
    test = pd.read_csv("reports/slices.csv")
    test = test[(test.slice == "all") | (test.model == "linear")].copy()
    test["coverage"] *= 100
    speed = pd.read_csv("reports/benchmark.csv")
    speed["passed"] = speed.passed.map({True: "да", False: "нет"})
    speed["model_p50_us"] = speed.model_p50_ms * 1000
    speed["model_p95_us"] = speed.model_p95_ms * 1000
    days = pd.DataFrame(transitions).merge(daily[["day", "missing", "psi", "drift"]], on="day")
    days["drift"] = days.drift.map({True: "да", False: "нет"})
    boot = read_json("reports/offline.json")["bootstrap"]
    update = read_json("reports/update.json")

    # В таблицах пишу те же названия, что и в README.
    names = {"median": "Медиана", "linear": "Линейная регрессия", "boosting": "Бустинг",
             "compact": "Линейная регрессия v2"}
    valid["model"] = valid.model.replace(names)
    test["model"] = test.model.replace(names)
    test["slice"] = test.slice.replace({
        "all": "Все заказы", "far": "Дальние поездки", "rain": "Дождь",
        "busy": "Высокая загрузка склада", "far_rain": "Дальние поездки в дождь"
    })
    days["stage"] = days.stage.replace({
        "shadow": "Проверка на копиях", "canary": "Часть заказов у v2",
        "stable": "Только v1", "production": "Только v2"
    })
    days["action"] = days.action.replace({
        "start_canary": "Подключаем v2", "hold": "Пока без изменений",
        "rollback": "Возвращаем v1", "recover": "Сервис снова в норме",
        "serve": "Работаем как обычно", "blocked": "Останавливаем запуск",
        "promote": "Переходим на v2"
    })

    text = ["# Как я проверял прогноз доставки"]
    text.append(table("Какую модель выбрать", valid, {
        "model": "Модель", "n": "Заказов на проверке", "mae_h": "Средняя ошибка, ч",
        "fit_ms": "Обучение, мс"
    }))
    text.append("Сначала я сравнил три варианта на валидации. Меньше всего ошибалась "
                "линейная регрессия. Для нее я еще отдельно посмотрел, что получается "
                "в дождь, при большой загрузке склада и на дальних маршрутах.")
    text.append(table("Как часто я занижал срок на тесте", test, {
        "model": "Модель", "slice": "Условия", "n": "Заказов", "mae_h": "MAE, ч",
        "under_count": "Позже прогноза, шт.", "under_h": "Недооценка на заказ, ч",
        "coverage": "В интервале, %", "width_h": "Ширина интервала, ч"
    }))
    text.append("Если заказ приезжал раньше, я ставил недооценку равной нулю. "
                "Для MAE учитывал и ранние, и поздние доставки.")
    text.append(f"По сравнению с медианой средняя ошибка уменьшилась на {number(-boot['delta_h'])} ч. "
                f"В тесте было {boot['n_users']} покупателей. Я повторил сравнение "
                f"{boot['repeats']} раз, каждый раз заново выбирая покупателей. "
                f"Доверительный интервал 95 % для снижения ошибки получился "
                f"от {number(-boot['high_h'])} до {number(-boot['low_h'])} ч.")

    text.append(table("Сколько времени занял запрос", speed, {
        "version": "Версия", "n": "Запросов", "errors": "Ошибок", "ok_rps": "Ответов в секунду",
        "http_p50_ms": "Медиана, мс", "http_p95_ms": "p95, мс",
        "scheduled_p95_ms": "p95 с ожиданием, мс", "passed": "Прошла проверку"
    }))
    text.append("Время ответа я считал с момента отправки запроса. Но иногда клиент опаздывал с отправкой. "
                "Поэтому еще посчитал p95 с момента, когда запрос должен был уйти по расписанию.")
    text.append(table("Сколько занимает сам расчет", speed, {
        "version": "Версия", "model_p50_us": "Медиана, мкс", "model_p95_us": "p95, мкс",
        "rss_max_mib": "Память сервиса, МиБ", "bundle_bytes": "Размер файлов модели, байт"
    }))
    text.append("Здесь признаки уже готовы. Я замерял только время прогноза. У v1 и v2 заказы "
                "одинаковые, а v3 я проверял позже на новых данных.")
    text.append(table("Что происходило в первые десять дней", days.head(10), {
        "day": "День", "stage": "Режим работы", "shadow_n": "Копий для v2",
        "candidate_n": "Заказов у v2", "candidate_errors": "Ошибок v2",
        "errors": "Всего ошибок", "missing": "Нет данных склада",
        "psi": "PSI", "drift": "Сдвиг подтвержден", "action": "Итог дня"
    }))
    text.append("В первый день ответы v2 нужны были только для сравнения. "
                "Дальше я отдельно считал ошибки v2 и ошибки по всем заказам. "
                "Так сразу видно, были ли проблемы у старой версии.")
    periods = quality_by_period(cohorts, cfg["data"]["drift_day"])
    if not periods.empty:
        text.append(table("Изменилась ли точность, когда дальних поездок стало больше", periods, {
            "period": "Период", "days": "Дней", "orders": "Заказов", "scored": "С прогнозом",
            "mae": "MAE, ч", "coverage": "В интервале, %"
        }))
        text.append("Я взял только те дни, за которые уже можно проверить все доставки. "
                    "Если сервис не дал прогноз, я учел это как сбой. В расчет MAE такой заказ не попал.")

    change = update["gain_h"] * 3600
    margin = cfg["training"]["improvement_h"] * 60
    direction = "меньше" if change >= 0 else "больше"
    text.append(f"## Стоило ли менять модель\n\nПосле повторного обучения средняя ошибка стала "
                f"{direction} на {number(abs(change), 1)} с. Я заранее решил менять модель, только если "
                f"ошибка уменьшится хотя бы на {margin:g} мин и сервис пройдет все проверки.")
    if update["decision"] == "keep_active":
        text.append(f"В итоге я оставил {update['active']}.")
    else:
        text.append(f"Теперь можно проверить v3 на копиях запросов. Пока отвечает {update['active']}.")
    Path("reports/summary.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
