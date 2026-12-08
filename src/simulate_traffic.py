"""Симуляция production-трафика для A/B теста (этапы 4-5 задания).

Берём hold-out (250 реальных заявок с дрифтом) и генерируем N_REQUESTS
запросов: каждый — случайная заявка (bootstrap) с уникальным user_id.
Отправляем на Flask-роутер: он выбирает вариант по sticky-хэшу,
предсказывает и логирует в logs/ab_logs.csv.

Одновременно сохраняем logs/truth.csv - "фактические исходы" заявок.
В бою feedback приходит асинхронно (дефолт виден только через месяцы),
здесь ground truth известен сразу из hold-out. Два файла держим раздельно
специально, чтобы показать feedback loop как отдельный этап.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import requests

from src import config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=config.N_REQUESTS)
    args = parser.parse_args()

    hold = pd.read_csv(config.DATA_DIR / "holdout.csv")
    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = rng.integers(0, len(hold), size=args.n)

    session = requests.Session()
    url = f"{config.ROUTER_URL}/predict"
    truths = []
    t0 = time.time()
    for i, j in enumerate(idx):
        row = hold.iloc[j]
        features = json.loads(row.to_json())
        y_true = int(features.pop(config.TARGET))
        resp = session.post(url, json={
            "user_id": f"u{i}",
            "request_id": f"sim-{i}",
            "features": features,
        }, timeout=10)
        resp.raise_for_status()
        truths.append({"request_id": f"sim-{i}", "user_id": f"u{i}", "y_true": y_true})
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{args.n} запросов, {time.time() - t0:.0f} c")

    pd.DataFrame(truths).to_csv(config.LOGS_DIR / "truth.csv", index=False)
    print(f"Готово: {args.n} запросов за {time.time() - t0:.0f} c")
    print(f"Логи роутера: {config.AB_LOG_PATH}")
    print(f"Ground truth: {config.LOGS_DIR / 'truth.csv'}")


if __name__ == "__main__":
    main()