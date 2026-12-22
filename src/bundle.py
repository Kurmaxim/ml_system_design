"""Вместе с моделью сохраняю порядок признаков и радиус интервала."""
import hashlib
import json
import math
from pathlib import Path
import pickle

from src.features import FEATURES, SCHEMA


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    Path(path).write_text(text + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_bundle(folder, version, model, radius, data_id, code_id, compact=False):
    folder = Path(folder) / version
    folder.mkdir(exist_ok=True, parents=True)
    if compact:
        # Масштаб можно учесть один раз в весах, а потом сразу подставлять данные заказа.
        scaler, regression = model[0], model[1]
        weights = regression.coef_ / scaler.scale_
        bias = regression.intercept_ - weights @ scaler.mean_
        path = folder / "linear.json"
        write_json(path, {"weights": weights.tolist(), "bias": float(bias)})
    else:
        path = folder / "pipeline.pkl"
        path.write_bytes(pickle.dumps(model, protocol=5))
    info = {"version": version, "features": FEATURES, "schema": SCHEMA, "radius_h": radius,
            "data_id": data_id, "code_id": code_id, "file": path.name, "sha256": sha(path)}
    write_json(folder / "manifest.json", info)
    return Bundle(folder)


class Bundle:
    def __init__(self, folder):
        self.folder = Path(folder)
        manifest = self.folder / "manifest.json"
        info = read_json(manifest)
        self.info = info
        self.version = info["version"]
        self.radius = info["radius_h"]
        if info["features"] != FEATURES or info["schema"] != SCHEMA or self.folder.name != self.version:
            raise ValueError("Не совпадает версия модели, схема или порядок признаков")
        if info["file"] not in ("linear.json", "pipeline.pkl"):
            raise ValueError("Ожидался файл linear.json или pipeline.pkl")
        path = self.folder / info["file"]
        if sha(path) != info["sha256"] or not 0 <= self.radius <= 167:
            raise ValueError("Повреждён комплект модели. Проверь файл с весами и радиус интервала")
        self.size_bytes = path.stat().st_size + manifest.stat().st_size
        self.fast = info["file"] == "linear.json"
        if self.fast:
            body = read_json(path)
            self.weights, self.bias = body["weights"], body["bias"]
            numbers = self.weights + [self.bias]
            if len(self.weights) != len(FEATURES) or not all(math.isfinite(x) for x in numbers):
                raise ValueError("Проверь число и значения коэффициентов модели")
        else:
            # Загружаю только свой файл pickle. Чужой файл может выполнить код.
            self.model = pickle.loads(path.read_bytes())

    def predict(self, x):
        if self.fast:
            value = self.bias + sum(w * v for w, v in zip(self.weights, x))
        else:
            value = float(self.model.predict([x])[0])
        return min(168.0, max(1.0, value))

    def result(self, x):
        y = self.predict(x)
        return {"prediction_h": y, "lower_h": max(1, y - self.radius),
                "upper_h": min(168, y + self.radius), "version": self.version,
                "schema": self.info["schema"], "data_id": self.info["data_id"]}
