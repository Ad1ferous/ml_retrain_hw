"""Webhook-уведомление о переходе модели в Staging (этап Notify из лекции).

Формат payload повторяет пример события MODEL_VERSION_TRANSITIONED_STAGE из лекции.
Событие всегда пишется в logs/notifications.log (audit trail),
и дополнительно отправляется HTTP POST на A/B-роутер, если он поднят.
"""
import json
from datetime import datetime, timezone

import mlflow
import requests
from mlflow.tracking import MlflowClient

from src import config


def main():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    stag = client.get_latest_versions(config.MODEL_NAME, stages=["Staging"])
    version = stag[0].version if stag else None

    validation = json.loads(
        (config.REPORTS_DIR / "validation.json").read_text(encoding="utf-8"))

    payload = {
        "event": "MODEL_VERSION_TRANSITIONED_STAGE",
        "model_name": config.MODEL_NAME,
        "version": str(version),
        "from_stage": "None",
        "to_stage": "Staging",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "description": (f"Challenger прошёл offline-валидацию: "
                        f"AUC gain={validation['auc_gain']:+.4f}. Готов к A/B тесту."),
        "metrics": validation["challenger"],
    }
    line = json.dumps(payload, ensure_ascii=False)

    with (config.LOGS_DIR / "notifications.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print("Webhook payload:")
    print(line)

    try:
        resp = requests.post(f"{config.ROUTER_URL}/webhook/mlflow", json=payload, timeout=5)
        print(f"Роутер ответил {resp.status_code}: {resp.text[:200]}")
    except requests.RequestException as exc:
        print(f"A/B роутер пока недоступен ({exc.__class__.__name__}). "
              f"Событие сохранено в logs/notifications.log")


if __name__ == "__main__":
    main()