"""Rollback-сценарий: перевод challenger в Archived и мгновенный откат трафика.

Закрывает пункт лекции 'Отсутствие shutdown/rollback сценариев — типовая ошибка'.
После выполнения:
1. v2 уходит из Staging в Archived
2. В Staging пусто -> роутер обнуляет долю B
3. 100% трафика мгновенно идёт champion (v1, Production)
4. Проверка: тестовый запрос всегда попадает в variant A
"""
import json
import time

import mlflow
import requests
from mlflow.tracking import MlflowClient

from src import config


def main():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()

    print("1. Текущее состояние Registry:")
    for stage in ["Production", "Staging", "Archived"]:
        versions = client.get_latest_versions(config.MODEL_NAME, stages=[stage])
        for v in versions:
            print(f"   {stage:12s} -> version {v.version} ({v.description[:60]})")

    print("\n2. Перевод challenger (Staging) в Archived...")
    stag = client.get_latest_versions(config.MODEL_NAME, stages=["Staging"])
    if not stag:
        print("   В Staging пусто — откатывать нечего")
        v = None
    else:
        v = stag[0].version
        client.transition_model_version_stage(
            name=config.MODEL_NAME, version=v, stage="Archived")
        print(f"   Version {v} -> Archived")

    print("\n3. Состояние после отката:")
    for stage in ["Production", "Staging", "Archived"]:
        versions = client.get_latest_versions(config.MODEL_NAME, stages=[stage])
        for v in versions:
            print(f"   {stage:12s} -> version {v.version}")

    print("\n4. Уведомление роутера через webhook...")
    payload = {
        "event": "MODEL_VERSION_TRANSITIONED_STAGE",
        "model_name": config.MODEL_NAME,
        "version": str(v) if v else "none",
        "from_stage": "Staging",
        "to_stage": "Archived",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "description": "Rollback: challenger отправлен в Archived, 100% трафика на champion",
    }
    try:
        resp = requests.post(f"{config.ROUTER_URL}/webhook/mlflow", json=payload, timeout=5)
        print(f"   Роутер ответил {resp.status_code}")
    except requests.RequestException as exc:
        print(f"   Роутер недоступен ({exc.__class__.__name__}), но Registry обновлён")

    print("\n5. Проверка: 5 тестовых запросов должны попасть в variant A...")
    session = requests.Session()
    url = f"{config.ROUTER_URL}/predict"
    features_template = {
        "checking_status": "<0", "duration": 24, "credit_history": "critical",
        "purpose": "radio_tv", "credit_amount": 1200, "savings_status": "<100",
        "employment": "1_x", "installment_commitment": 4,
        "personal_status": "male_div", "other_parties": "none",
        "residence_since": 2, "property_magnitude": "real_estate",
        "age": 35, "other_payment_plans": "none", "housing": "own",
        "existing_credits": 2, "job": "skilled", "num_dependents": 1,
        "own_telephone": "none", "foreign_worker": "yes",
    }
    variants = []
    for i in range(5):
        # body создаём внутри цикла — f-строки подставляют i напрямую,
        # без .format() по всей JSON-структуре
        body = {
            "user_id": f"rollback_test_{i}",
            "request_id": f"rollback-{i}",
            "features": features_template,
        }
        resp = session.post(url, json=body, timeout=5)
        variants.append(resp.json()["variant"])
    print(f"   Варианты: {variants}")
    if all(v == "A" for v in variants):
        print("   ROLLBACK SUCCESSFUL: 100% трафика на champion")
    else:
        print(f"   ВНИМАНИЕ: часть запросов ушла в B ({variants.count('B')} из 5)")


if __name__ == "__main__":
    main()