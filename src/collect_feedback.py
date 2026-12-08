"""Feedback loop из лекции: соединяем предсказания с фактическими исходами.

logs/ab_logs.csv (что модель ответила) INNER JOIN logs/truth.csv
(что произошло на самом деле) по request_id. На выходе - единая таблица
logs/feedback.csv: variant, model_version, proba, pred, y_true, profit.
Ручные тестовые запросы (request_id без префикса sim-) отсекаются джином.
"""
import pandas as pd

from src import config
from src.evaluation import profit_per_request


def main():
    logs = pd.read_csv(config.AB_LOG_PATH)
    truth = pd.read_csv(config.LOGS_DIR / "truth.csv")
    fb = logs.merge(truth, on=["request_id", "user_id"], how="inner")
    fb["profit"] = profit_per_request(fb["y_true"], fb["pred"])
    fb.to_csv(config.FEEDBACK_PATH, index=False)

    print(f"Соединено записей: {len(fb)} (логи {len(logs)}, truth {len(truth)})")
    print(fb.groupby("variant").agg(
        n=("pred", "size"),
        approval_rate=("pred", "mean"),
        avg_proba=("proba", "mean"),
        profit_per_request=("profit", "mean"),
    ).round(4))


if __name__ == "__main__":
    main()