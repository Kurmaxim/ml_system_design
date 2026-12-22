"""Этот файл запускает всю работу от создания заказов до проверки новой модели."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import tomllib

from src.bundle import read_json, sha, write_json

os.chdir(Path(__file__).resolve().parent)
config = Path("configs/config.json")
cfg = read_json(config)
# Число потоков везде одинаковое, чтобы можно было сравнить время работы.
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = str(cfg["service"]["threads"])

import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

from data.generate import generate
from src.benchmark import benchmark, payload
from src.features import Store, assemble
from src.monitor import delayed, immediate
from src.replay import replay
from src.report import summary
from src.retrain import update
from src.samples import split_orders
from src.train import train


def fingerprint(files):
    sums = {p.as_posix(): sha(p) for p in sorted(files)}
    digest = hashlib.sha256(json.dumps(sums, sort_keys=True).encode()).hexdigest()
    return digest, sums


def machine():
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            cpu = winreg.QueryValueEx(handle, "ProcessorNameString")[0].strip()
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    names = [dep.split("==")[0] for dep in project["dependencies"]]
    return {"os": platform.platform(), "cpu": cpu, "logical_cpus": os.cpu_count(),
            "ram_gib": round(psutil.virtual_memory().total / 2**30, 2),
            "python": platform.python_version(), "packages": {n: version(n) for n in names}}


def prepare():
    folder = Path("data/generated")
    for path in (folder, Path("artifacts"), Path("reports")):
        path.mkdir(parents=True, exist_ok=True)
    orders, events = generate(cfg)
    for name, df in [("orders", orders), ("events", events)]:
        df.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n", float_format="%.17g")

    data_id, files = fingerprint([folder / "orders.csv", folder / "events.csv"])
    sources = [Path("run.py"), config, Path("pyproject.toml"), Path("uv.lock")]
    code_id, code = fingerprint(sources + list(Path("src").glob("*.py")) + list(Path("data").glob("*.py")))
    write_json("reports/run.json", {
        "data_id": data_id, "data_sha256": files, "code_id": code_id, "code_sha256": code,
        "config": cfg, "machine": machine()
    })

    store = Store.load(folder / "events.csv")
    orders = assemble(orders, store)
    parts, periods, end = split_orders(orders, cfg)
    periods.to_csv("reports/splits.csv", index=False)
    return parts, store, end, data_id, code_id


def main():
    print("1. Создаем заказы и смотрим, что было известно на момент покупки", flush=True)
    parts, store, end, data_id, code_id = prepare()
    test = parts["test"]
    write_json("reports/example.json", payload(test.iloc[0]))

    print("2. Сравниваем медиану, линейную регрессию и бустинг", flush=True)
    stable, compact, passed = train(parts, cfg, data_id, code_id)

    print("3. Замеряем, сколько времени уходит на прогноз и на весь запрос", flush=True)
    before, first = benchmark(stable, test, cfg)
    after, second = benchmark(compact, test, cfg)

    print("4. Проверяем, вернется ли сервис к старой версии при сбое", flush=True)
    eligible = passed and before["passed"] and after["passed"]
    log, transitions, active = replay(parts["replay"], store, stable, compact, cfg, eligible)
    write_json("artifacts/active.json", {
        "version": active.version, "manifest_sha256": sha(active.folder / "manifest.json"),
        "events_sha256": sha(Path("data/generated/events.csv"))
    })
    log.to_csv("reports/requests.csv", index=False)
    with open("reports/transitions.jsonl", "w", encoding="utf-8") as file:
        for record in transitions:
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=file)

    daily, alerts = immediate(log, parts["train"], cfg)
    cohorts = delayed(log, parts["replay"], end, cfg["maturity_hours"])
    daily.to_csv("reports/daily.csv", index=False)
    alerts.to_csv("reports/alerts.csv", index=False)
    cohorts.to_csv("reports/cohorts.csv", index=False)

    print("5. Добавляем новые заказы и проверяем, стала ли модель точнее", flush=True)
    report, updated, third = update(parts, active, log, cfg, data_id, code_id)
    write_json("reports/update.json", report)
    pd.DataFrame([before, after, updated]).to_csv("reports/benchmark.csv", index=False)
    pd.concat([first, second, third]).to_csv("reports/measurements.csv", index=False)
    summary(cfg, transitions, daily, cohorts)
    print(f"Сейчас работает {active.version}. Результаты можно посмотреть в reports/summary.md")


if __name__ == "__main__":
    with threadpool_limits(limits=cfg["service"]["threads"]):
        main()
