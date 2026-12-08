# Базовый образ Airflow с Python 3.11 — той же версии, что и на хосте
FROM apache/airflow:2.10.5-python3.11

# Отдельное окружение для ML-задач.
# PyCaret и Airflow имеют несовместимые пины зависимостей,
# поэтому изолируем их: Airflow живёт в системном Python, ML — в mlvenv.
RUN python -m venv /opt/airflow/mlvenv && \
    /opt/airflow/mlvenv/bin/pip install --no-cache-dir --upgrade pip && \
    /opt/airflow/mlvenv/bin/pip install --no-cache-dir \
        "pycaret==3.3.2" \
        "scikit-learn>=1.4.2,<1.5" \
        "mlflow==2.16.0" \
        "sqlalchemy>=2.0.36,<2.1" \
        "python-dotenv>=1.0" \
        "requests>=2.31"

# LightGBM (тянется как зависимость PyCaret) — нативная библиотека,
# динамически линкуется с OpenMP-рантаймом libgomp.so.1.
# В slim-образе Debian его нет, на Windows не нужен (там DLL со статическим OpenMP).
USER root
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*
USER airflow