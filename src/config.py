"""Единая точка конфигурации: все параметры читаются из .env.

Один и тот же код работает и на Windows, и внутри контейнера Airflow:
пути считаются от расположения файла, а не от текущей директории.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Корень проекта: .../ml_retrain_hw (или /opt/airflow внутри контейнера)
BASE_DIR = Path(__file__).resolve().parent.parent

# load_dotenv НЕ перезаписывает уже заданные переменные окружения,
# поэтому в Docker можно переопределить адрес MLflow через environment.
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
REPORTS_DIR = BASE_DIR / "reports"
for _d in (DATA_DIR, MODELS_DIR, LOGS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _in_container() -> bool:
    """Признак запуска внутри Docker-контейнера."""
    return Path("/.dockerenv").exists()


def _host_uri(uri: str) -> str:
    """localhost/127.0.0.1 изнутри контейнера указывают на сам контейнер.
    MLflow и Flask живут на хосте Windows, поэтому при запуске в контейнере
    адрес подменяется на host.docker.internal (см. extra_hosts в compose)."""
    if not _in_container():
        return uri
    return uri.replace("127.0.0.1", "host.docker.internal").replace("localhost", "host.docker.internal")


MLFLOW_TRACKING_URI = _host_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
ROUTER_URL = _host_uri(os.getenv("ROUTER_URL", "http://127.0.0.1:8000"))
MODEL_NAME = os.getenv("MODEL_NAME", "CreditScoringModel")
TARGET = os.getenv("TARGET", "class")

PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", "0.2"))
PSI_BINS = int(os.getenv("PSI_BINS", "10"))
PSI_MIN_CATEGORY_SHARE = float(os.getenv("PSI_MIN_CATEGORY_SHARE", "0.05"))
KS_ALPHA = float(os.getenv("KS_ALPHA", "0.05"))
MIN_AUC_GAIN = float(os.getenv("MIN_AUC_GAIN", "0.0"))

AB_TRAFFIC_B = float(os.getenv("AB_TRAFFIC_B", "0.5"))
ROUTER_PORT = int(os.getenv("ROUTER_PORT", "8000"))
N_REQUESTS = int(os.getenv("N_REQUESTS", "2000"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))

AB_LOG_PATH = LOGS_DIR / "ab_logs.csv"
FEEDBACK_PATH = LOGS_DIR / "feedback.csv"