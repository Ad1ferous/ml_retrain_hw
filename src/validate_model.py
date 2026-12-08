"""Offline-валидация: Challenger (Staging) против Champion (Production) на hold-out.
"""
import json
import sys

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from src import config
from src.evaluation import compute_metrics


def main():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()

    prod = client.get_latest_versions(config.MODEL_NAME, stages=["Production"])
    stag = client.get_latest_versions(config.MODEL_NAME, stages=["Staging"])
    if not prod or not stag:
        print("Нет версии в Production или в Staging — валидация невозможна")
        sys.exit(1)
    versions = {"champion": prod[0].version, "challenger": stag[0].version}

    hold = pd.read_csv(config.DATA_DIR / "holdout.csv")
    X, y = hold.drop(columns=[config.TARGET]), hold[config.TARGET]

    results = {}
    for role, version in versions.items():
        model = mlflow.sklearn.load_model(f"models:/{config.MODEL_NAME}/{version}")
        results[role] = compute_metrics(y, model.predict(X), model.predict_proba(X)[:, 1])
        shown = {k: round(v, 4) for k, v in results[role].items() if isinstance(v, float)}
        print(f"{role} v{version}: {shown}")

    auc_gain = results["challenger"]["roc_auc"] - results["champion"]["roc_auc"]
    profit_gain = results["challenger"]["profit_per_request"] - results["champion"]["profit_per_request"]
    passed = bool(auc_gain >= config.MIN_AUC_GAIN)

    report = {
        "model_name": config.MODEL_NAME,
        "versions": versions,
        "n_holdout": int(len(hold)),
        "min_auc_gain": config.MIN_AUC_GAIN,
        "auc_gain": round(auc_gain, 4),
        "profit_gain": round(profit_gain, 4),
        "passed": passed,
        **results,
    }
    (config.REPORTS_DIR / "validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"AUC gain = {auc_gain:+.4f}, profit gain = {profit_gain:+.4f}")
    if passed:
        print(f"VALIDATION PASSED: challenger v{versions['challenger']} остаётся в Staging и уходит в A/B тест")
    else:
        client.transition_model_version_stage(
            name=config.MODEL_NAME, version=versions["challenger"], stage="Archived")
        print(f"VALIDATION FAILED: challenger v{versions['challenger']} хуже champion, отправлен в Archived")
        sys.exit(1)


if __name__ == "__main__":
    main()