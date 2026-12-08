"""A/B роутер (этап 4 задания): Flask API, направляющий заявки между
Champion (Production) и Challenger (Staging) с sticky-роутингом по user_id.

Три механизма из лекции реализованы здесь:
1. Sticky routing: вариант = hash(user_id) % 100 < traffic_b.
   Один user_id всегда получает одну и ту же модель (консистентность UX
   и корректность статистики: один пользователь = одна группа).
2. Динамическая доля трафика: переменная traffic_b меняется через POST /traffic
   без рестарта процесса (canary 90/10 -> 50/50 -> ...).
3. Webhook-приёмник: POST /webhook/mlflow ловит события Registry
   (MODEL_VERSION_TRANSITIONED_STAGE) - роутер узнаёт о новых версиях.

Каждый запрос логируется в logs/ab_logs.csv: request_id, user_id, вариант,
версия модели из Registry, предсказание, вероятность, latency.
"""
import csv
import hashlib
import json
import threading
import time
from datetime import datetime, timezone

import mlflow
import pandas as pd
from flask import Flask, jsonify, request
from mlflow.tracking import MlflowClient

from src import config
from src.evaluation import compute_metrics

app = Flask(__name__)

# Единственный изменяемый в рантайме параметр - доля трафика на challenger.
STATE = {"traffic_b": config.AB_TRAFFIC_B, "last_event": None}
LOCK = threading.Lock()

# Колонки CSV-лога: всё, что требует чек-лист "что логировать в production".
LOG_COLUMNS = ["request_id", "timestamp", "user_id", "variant", "model_version",
               "stage", "proba", "pred", "latency_ms"]

MODELS = {}  # {"A": (mlflow_model, version), "B": (...)}


def load_models():
    """Читаем актуальные версии прямо из Registry - не из конфига.
    Это и есть 'Registry как центральная точка управления жизненным циклом':
    сменили стадию - роутер подхватил без рестарта (или по webhook).

    Если в Staging пусто (challenger ушёл в Archived) - доля B обнуляется,
    весь трафик мгновенно идёт champion. Это встроенный rollback.
    """
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    loaded = {}
    for variant, stage in [("A", "Production"), ("B", "Staging")]:
        versions = client.get_latest_versions(config.MODEL_NAME, stages=[stage])
        if not versions:
            print(f"Нет модели в стадии {stage} - вариант {variant} выключен")
            continue
        v = versions[0].version
        loaded[variant] = (mlflow.sklearn.load_model(f"models:/{config.MODEL_NAME}/{v}"), v)
        print(f"Загружен {variant} ({stage}): version {v}")
    MODELS.clear()
    MODELS.update(loaded)
    # Если challenger исчез (Archived) - доля B обнуляется, весь трафик на A.
    if "B" not in MODELS:
        with LOCK:
            STATE["traffic_b"] = 0.0
        print("Staging пуст - traffic_b обнулён, 100% трафика на champion")


def assign_variant(user_id: str) -> str:
    """Sticky-роутинг: детерминированный хэш user_id в диапазон 0..99."""
    h = int(hashlib.md5(str(user_id).encode()).hexdigest(), 16) % 100
    with LOCK:
        share_b = STATE["traffic_b"]
    if "B" not in MODELS or h >= int(share_b * 100):
        return "A"
    return "B"


def log_row(row: dict):
    new_file = not config.AB_LOG_PATH.exists()
    with config.AB_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


@app.post("/predict")
def predict():
    payload = request.get_json(force=True)
    user_id = payload.get("user_id")
    request_id = payload.get("request_id") or f"req-{int(time.time()*1000)}"
    if not user_id:
        return jsonify({"error": "user_id is required"}), 400

    variant = assign_variant(user_id)
    model, version = MODELS[variant]
    stage = "Production" if variant == "A" else "Staging"

    # Фичи приходят в JSON; приводим к DataFrame с теми же колонками,
    # что были на обучении. Предобработка внутри sklearn Pipeline модели.
    df = pd.DataFrame([payload["features"]])
    t0 = time.perf_counter()
    proba = float(model.predict_proba(df)[0, 1])
    pred = int(model.predict(df)[0])
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    row = {
        "request_id": request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "user_id": user_id,
        "variant": variant,
        "model_version": version,
        "stage": stage,
        "proba": proba,
        "pred": pred,
        "latency_ms": latency_ms,
    }
    log_row(row)
    return jsonify(row)


@app.post("/traffic")
def set_traffic():
    """Динамическая доля трафика на challenger без рестарта: {"traffic_b": 0.3}."""
    value = float(request.get_json(force=True)["traffic_b"])
    if not 0.0 <= value <= 1.0:
        return jsonify({"error": "traffic_b must be in [0, 1]"}), 400
    with LOCK:
        STATE["traffic_b"] = value
    return jsonify({"traffic_b": value, "note": "доля применена к новым запросам"})


@app.get("/traffic")
def get_traffic():
    with LOCK:
        return jsonify({"traffic_b": STATE["traffic_b"],
                        "loaded_variants": sorted(MODELS.keys())})


@app.post("/webhook/mlflow")
def webhook():
    """Приёмник событий Registry (сценарий webhook из лекции).

    ИСПРАВЛЕНИЕ: load_models() вызывается при ЛЮБОМ событии смены стадии,
    а не только при переходе в Staging. Это критично для rollback-сценария:
    когда challenger уходит в Archived, роутер должен мгновенно перечитать
    Registry и обнулить долю B.
    """
    event = request.get_json(force=True)
    with LOCK:
        STATE["last_event"] = event
    print("WEBHOOK:", json.dumps(event, ensure_ascii=False)[:300])
    # Перечитываем модели при любом событии смены стадии
    load_models()
    return jsonify({"status": "received"})


@app.get("/stats")
def stats():
    """Быстрая сводка по накопленному логу: кто сколько трафика получил."""
    if not config.AB_LOG_PATH.exists():
        return jsonify({"total": 0})
    df = pd.read_csv(config.AB_LOG_PATH)
    out = {"total": int(len(df)), "by_variant": df["variant"].value_counts().to_dict(),
           "approval_rate": df.groupby("variant")["pred"].mean().round(4).to_dict(),
           "avg_latency_ms": df.groupby("variant")["latency_ms"].mean().round(2).to_dict()}
    with LOCK:
        out["traffic_b"] = STATE["traffic_b"]
        out["last_event"] = STATE["last_event"]
    return jsonify(out)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "models": {k: v[1] for k, v in MODELS.items()}})


if __name__ == "__main__":
    load_models()
    from waitress import serve
    print(f"A/B роутер: http://127.0.0.1:{config.ROUTER_PORT}")
    serve(app, host="0.0.0.0", port=config.ROUTER_PORT, threads=8)