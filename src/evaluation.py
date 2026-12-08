"""Единый расчёт ML-метрик и бизнес-метрики. Используется везде:
обучение, offline-валидация champion/challenger, анализ A/B-логов.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

# Бизнес-модель кредитного скоринга (условные единицы на одну заявку):
#   одобрили хорошего клиента -> +1 (прибыль от процентов)
#   одобрили плохого          -> -3 (потеря тела кредита)
#   отказали                  ->  0 (упущенную выгоду не считаем убытком)
PROFIT_APPROVE_GOOD = 1.0
PROFIT_APPROVE_BAD = -3.0
PROFIT_REJECT = 0.0


def profit_per_request(y_true, y_pred) -> np.ndarray:
    """Прибыль по каждой заявке. Бизнес KPI = среднее по заявкам."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    approved = y_pred == 1
    return np.where(
        approved,
        np.where(y_true == 1, PROFIT_APPROVE_GOOD, PROFIT_APPROVE_BAD),
        PROFIT_REJECT,
    )


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "approval_rate": float(y_pred.mean()),
        "profit_per_request": float(profit_per_request(y_true, y_pred).mean()),
    }
    if y_proba is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, np.asarray(y_proba, dtype=float)))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    return out