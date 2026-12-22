"""Сколько времени занимает сам прогноз и сколько приходится ждать ответа сервиса."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import socket
import subprocess
import sys
from time import perf_counter, sleep

import httpx
import pandas as pd
import psutil

from src.evaluate import p95
from src.features import matrix


def payload(row):
    return {"order_id": row.order_id, "user_id": row.user_id,
            "warehouse_id": row.warehouse_id, "weather": row.weather,
            "distance_km": row.distance_km, "predicted_at": row.predicted_at.isoformat()}


def wait_ready(client, process, version):
    deadline = perf_counter() + 90
    while perf_counter() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Сервис остановился до первого запроса")
        try:
            info = client.get("/health/ready").json()
        except httpx.ConnectError:
            sleep(0.1)
            continue
        if info["version"] != version:
            raise RuntimeError("Сервис запустился с другой версией модели")
        # В Windows проверяю память того процесса, который отвечает на запросы.
        return psutil.Process(info["pid"])
    raise TimeoutError("Сервис не успел запуститься за 90 секунд")


@contextmanager
def local_server(version):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, "-B", "-m", "src.service", "--version", version,
               "--port", str(port)]
    process = subprocess.Popen(command)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=3) as client:
            yield client, wait_ready(client, process, version)
    finally:
        if process.poll() is None:
            process.terminate()
        process.wait(timeout=10)


def send(client, body, expected, origin, scheduled):
    row = {"code": 0, "reason": "", "diff_h": None}
    start = perf_counter()
    try:
        response = client.post("/predict", json=body)
    except httpx.TransportError as error:
        row["reason"] = type(error).__name__
        response = None
    row["http_ms"] = (perf_counter() - start) * 1000
    row["start_s"] = start - origin
    row["scheduled_s"] = scheduled
    if response is None:
        return row

    row["code"] = response.status_code
    if response.status_code != 200:
        row["reason"] = response.text
        return row

    result = response.json()
    for field in ("version", "schema", "data_id", "order_id"):
        if result.get(field) != expected[field]:
            row["reason"] = "wrong_" + field
            break
    fields = ("prediction_h", "lower_h", "upper_h")
    row["diff_h"] = max(abs(result[k] - expected[k]) for k in fields)
    return row


def summarize(bundle, raw, settings):
    budget = settings["budget_ms"]
    rps = settings["rps"]
    duration = settings["requests"] / rps
    raw["finish_s"] = raw.start_s + raw.http_ms / 1000
    raw["schedule_lag_ms"] = (raw.start_s - raw.scheduled_s) * 1000
    raw["scheduled_ms"] = raw.schedule_lag_ms + raw.http_ms
    raw["error"] = (raw.reason != "") | (raw.code != 200)

    # Если последний ответ пришел позже плана, учитываю и это время.
    elapsed = raw.groupby("repeat").finish_s.max().clip(lower=duration).sum()
    latency = p95(raw.http_ms)
    total = p95(raw.scheduled_ms)
    errors = int(raw.error.sum())
    error_rate = errors / len(raw)
    diff = raw.diff_h.max()
    rss = max(raw.rss_warm_bytes.max(), raw.rss_after_repeat_bytes.max())
    ok = (error_rate <= settings["error_limit"] and diff <= settings["parity_atol_h"]
          and latency <= budget and total <= budget)
    return {
        "version": bundle.version, "n": len(raw), "errors": errors,
        "error_rate": error_rate, "offered_rps": rps,
        "ok_rps": (len(raw) - errors) / elapsed, "max_lag_ms": raw.schedule_lag_ms.max(),
        "scheduled_p95_ms": total, "scheduled_over_budget": int((raw.scheduled_ms > budget).sum()),
        "http_p50_ms": raw.http_ms.median(), "http_p95_ms": latency,
        "model_p50_ms": raw.model_ms.median(), "model_p95_ms": p95(raw.model_ms),
        "rss_max_mib": rss / 2**20, "bundle_bytes": bundle.size_bytes,
        "max_diff_h": diff, "passed": bool(ok),
    }


def benchmark(bundle, frame, cfg):
    settings = cfg["service"]
    warm, rps = settings["warmup"], settings["rps"]
    n, repeats = settings["requests"], settings["repeats"]
    count = warm + n * repeats
    if len(frame) < count:
        raise ValueError("Для прогрева и всех повторов не хватает заказов")
    sample = frame.iloc[:count]
    orders = [payload(row) for row in sample.itertuples()]
    features = matrix(sample).tolist()

    # Здесь признаки уже готовы. Засекаю только время прогноза.
    times = []
    for x in features:
        start = perf_counter()
        bundle.predict(x)
        times.append(1000 * (perf_counter() - start))
    expected = [{"order_id": order["order_id"], **bundle.result(x)}
                for order, x in zip(orders, features)]

    rows = []
    with local_server(bundle.version) as (client, worker), ThreadPoolExecutor(4) as pool:
        for order in orders[:warm]:
            client.post("/predict", json=order).raise_for_status()
        warm_rss = worker.memory_info().rss

        # Первые запросы нужны для прогрева. В итогах их пропускаю.
        for repeat in range(repeats):
            first = warm + repeat * n
            jobs = []
            origin = perf_counter()
            # Следующий запрос отправляю по расписанию, даже если предыдущий еще в работе.
            for i in range(first, first + n):
                scheduled = (i - first) / rps
                sleep(max(0, origin + scheduled - perf_counter()))
                jobs.append(pool.submit(send, client, orders[i], expected[i], origin, scheduled))

            replies = [job.result() for job in jobs]
            rss = worker.memory_info().rss
            for i, reply in enumerate(replies, first):
                rows.append({"version": bundle.version, "repeat": repeat + 1,
                             "order_id": orders[i]["order_id"], "model_ms": times[i], **reply,
                             "worker_pid": worker.pid, "rss_after_repeat_bytes": rss,
                             "rss_warm_bytes": warm_rss})
            sleep(max(0, origin + n / rps - perf_counter()))

    raw = pd.DataFrame(rows)
    return summarize(bundle, raw, settings), raw
