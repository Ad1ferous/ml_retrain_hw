"""Этапы 2-3 задания: AutoML (PyCaret) + регистрация в MLflow Model Registry.

Запуск:
    python -m src.train_automl --role champion     # эталон         -> v1 -> Production
    python -m src.train_automl --role challenger   # эталон+current -> vN -> Staging

Ключевые нюансы:
* setup(log_experiment=True): PyCaret сам создаёт по run на каждый алгоритм
  и логирует параметры, метрики кросс-валидации и артефакт модели в MLflow.
* Финальная модель — sklearn Pipeline со ВСЕЙ предобработкой внутри.
  В inference не нужно повторять кодирование и импутацию: train == prod.
* holdout.csv не участвует ни в setup, ни в compare_models — утечки нет.
"""
import argparse
import json

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from pycaret.classification import (compare_models, finalize_model, pull,
                                    save_model, setup)

from src import config
from src.evaluation import compute_metrics

EXPERIMENT_NAME = "credit_scoring_retraining"


def load_train(role: str):
    ref = pd.read_csv(config.DATA_DIR / "reference.csv")
    if role == "champion":
        return ref, ["reference"]
    cur = pd.read_csv(config.DATA_DIR / "current.csv")
    return pd.concat([ref, cur], ignore_index=True), ["reference", "current"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=["champion", "challenger"], required=True)
    args = parser.parse_args()
    role = args.role
    stage = "Production" if role == "champion" else "Staging"

    train_df, sources = load_train(role)
    holdout = pd.read_csv(config.DATA_DIR / "holdout.csv")

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    print(f"MLflow: {config.MLFLOW_TRACKING_URI} | модель: {config.MODEL_NAME} | роль: {role}")
    print(f"Обучение на {len(train_df)} строках ({', '.join(sources)}), holdout {len(holdout)} строк")

    print("\n1. PyCaret setup (логирование экспериментов включено)...")
    setup(
        data=train_df,
        target=config.TARGET,
        session_id=config.RANDOM_STATE,
        fold=5,
        n_jobs=1,
        log_experiment=True,
        experiment_name=EXPERIMENT_NAME,
        log_plots=False,
        log_data=False,
        html=False,
        verbose=False,
    )

    print("\n2. compare_models: перебор алгоритмов с кросс-валидацией (2-5 минут)...")
    best = compare_models(sort="AUC", n_select=1)
    cv_table = pull()                      # таблица CV-метрик по всем алгоритмам
    cv_path = config.REPORTS_DIR / f"cv_{role}.csv"
    cv_table.to_csv(cv_path, index=False)
    print(cv_table.head(5).to_string(index=False))
    best_name = str(cv_table.iloc[0]["Model"])
    best_cv_auc = float(cv_table.iloc[0]["AUC"])

    print("\n3. finalize_model: дообучение победителя на всех доступных данных...")
    final = finalize_model(best)
    save_model(final, str(config.MODELS_DIR / f"{role}_pipeline"))

    print("\n4. Offline-оценка на holdout...")
    X = holdout.drop(columns=[config.TARGET])
    y = holdout[config.TARGET]
    metrics = compute_metrics(y, final.predict(X), final.predict_proba(X)[:, 1])
    print({k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})

    print("\n5. Логирование финальной модели и регистрация в Registry...")
    mlflow.end_run()                       # закрываем run, который открыл PyCaret
    with mlflow.start_run(run_name=f"{role}_final") as run:
        mlflow.log_params({
            "role": role,
            "train_sources": ",".join(sources),
            "n_train": len(train_df),
            "best_model": best_name,
            "automl_sort_metric": "AUC",
            "cv_folds": 5,
            "session_id": config.RANDOM_STATE,
        })
        mlflow.log_metric("cv_auc", best_cv_auc)
        mlflow.log_metrics({f"holdout_{k}": v for k, v in metrics.items()})
        mlflow.log_artifact(str(cv_path))
        mlflow.sklearn.log_model(final, artifact_path="model")
        run_id = run.info.run_id

    mv = mlflow.register_model(f"runs:/{run_id}/model", config.MODEL_NAME)
    client = MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)
    client.transition_model_version_stage(
        name=config.MODEL_NAME,
        version=mv.version,
        stage=stage,
        archive_existing_versions=(stage == "Production"),
    )
    client.set_model_version_tag(config.MODEL_NAME, mv.version, "role", role)
    client.update_model_version(
        name=config.MODEL_NAME,
        version=mv.version,
        description=(f"{role}: {best_name}, обучена на {', '.join(sources)}; "
                     f"holdout F1={metrics['f1']:.4f}, ROC-AUC={metrics['roc_auc']:.4f}"),
    )

    summary = {
        "role": role, "version": mv.version, "stage": stage, "run_id": run_id,
        "best_model": best_name, "cv_auc": best_cv_auc,
        "n_train": len(train_df), "train_sources": sources, "metrics": metrics,
    }
    (config.REPORTS_DIR / f"train_{role}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nГотово: {config.MODEL_NAME} v{mv.version} -> стадия {stage}")
    print(f"Победитель AutoML: {best_name} (CV AUC = {best_cv_auc:.4f})")


if __name__ == "__main__":
    main()