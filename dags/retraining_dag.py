"""DAG автоматического переобучения при обнаружении data drift.

Запуск: вручную из UI (schedule=None), чтобы переобучение не шло вхолостую.
MLflow-сервер и A/B-роутер живут на хосте Windows, контейнер обращается к ним
через host.docker.internal (см. docker-compose.yml).

Два Python-окружения в одном контейнере (осознанный выбор, см. Dockerfile):
* системный Python Airflow - планировщик и этот файл;
* /opt/airflow/mlvenv      - PyCaret + MLflow, им запускаются ML-задачи.
"""
import json
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator
from airflow.sensors.filesystem import FileSensor

# Python из отдельного ML-окружения и рабочая папка проекта внутри контейнера
PY = "/opt/airflow/mlvenv/bin/python"
CWD = "/opt/airflow"
DRIFT_REPORT = "/opt/airflow/reports/drift_report.json"
ALERT_LOG = "/opt/airflow/logs/alerts.log"


def alert_failure(context):
    """on_failure_callback: пишет алерт в файл (ветка 'Alert' из лекции).

    'Rollback' здесь происходит автоматически и по своей конструкции:
    в эту минуту в Production всё ещё старая версия, роутер продолжает
    отдавать ей весь трафик. Неудачный challenger либо не создан,
    либо валидатор уже отправил его в Archived. Откатывать нечего.
    """
    ti = context.get("task_instance")
    line = json.dumps({
        "event": "PIPELINE_TASK_FAILED",
        "dag": getattr(context.get("dag"), "dag_id", "?"),
        "task": getattr(ti, "task_id", "?"),
        "run_id": getattr(ti, "run_id", "?"),
        "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }, ensure_ascii=False)
    with open(ALERT_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print("ALERT written to", ALERT_LOG)


def decide_drift(**context):
    """Trigger по условию: читаем результат PSI-детектора.

    drift_detected=True  -> идём переобучаться;
    drift_detected=False -> в ветку end_no_drift, переобучение не запускается.
    """
    with open(DRIFT_REPORT, encoding="utf-8") as f:
        report = json.load(f)
    max_psi = report["max_psi"]
    threshold = report["psi_threshold"]
    print(f"MAX_PSI={max_psi} | порог={threshold} | "
          f"дрифтирующих признаков={report['n_drifted_features']} из {report['n_features']}")
    if report["drift_detected"]:
        print("DRIFT -> запускаем AutoML")
        return "train_challenger"
    print("NO DRIFT -> переобучение не требуется")
    return "end_no_drift"


DOC = """
### Пайплайн автоматического переобучения (кредитный скоринг)

| Задача | Оператор | Что делает |
|---|---|---|
| wait_for_data | FileSensor | ждёт поступления новых данных |
| check_drift | BashOperator | PSI + KS-тест, пишет reports/drift_report.json |
| drift_decided | BranchPythonOperator | триггер по условию: PSI > 0.2? |
| train_challenger | BashOperator | PyCaret AutoML -> MLflow -> стадия Staging |
| validate | BashOperator | Champion vs Challenger на hold-out |
| notify | BashOperator | webhook-уведомление о переходе в Staging |
| end_no_drift | EmptyOperator | ветка «дрифта нет» |

Финальный переход Staging -> Production **не** автоматизирован в этом DAG:
он выполняется только после A/B теста на реальном трафике и решения человека.
Это сознательный human-in-the-loop: цена ошибки в кредитном скоринге высока.
"""

default_args = {
    "owner": "ml_engineer",
    "start_date": datetime(2026, 12, 1),
    "retries": 0,
    "on_failure_callback": alert_failure,
}

with DAG(
    dag_id="retraining_pipeline",
    description="Drift-triggered retraining: PSI -> PyCaret AutoML -> MLflow -> validate -> notify",
    doc_md=DOC,
    schedule=None,                 # только ручной запуск из UI
    catchup=False,
    is_paused_upon_creation=False,
    max_active_runs=1,
    dagrun_timeout=timedelta(hours=1),
    default_args=default_args,
    tags=["retraining", "drift", "automl", "mlflow"],
) as dag:

    wait_for_data = FileSensor(
        task_id="wait_for_data",
        filepath=f"{CWD}/data/current.csv",
        poke_interval=10,
        timeout=120,
        mode="poke",
        doc_md="Sensor: ожидание новых данных (этап Data Ingestion).",
    )

    check_drift = BashOperator(
        task_id="check_drift",
        bash_command=f"{PY} -m src.check_drift",
        cwd=CWD,
        doc_md="PSI + KS-тест между reference и current.",
    )

    drift_decided = BranchPythonOperator(
        task_id="drift_decided",
        python_callable=decide_drift,
        doc_md="Trigger: продолжаем пайплайн только при PSI > порога.",
    )

    end_no_drift = EmptyOperator(
        task_id="end_no_drift",
        doc_md="Дрифта нет - переобучение не запускается.",
    )

    train_challenger = BashOperator(
        task_id="train_challenger",
        bash_command=f"{PY} -m src.train_automl --role challenger",
        cwd=CWD,
        env={"PYTHONUNBUFFERED": "1"},   # логи идут в реальном времени, а не блоками
        execution_timeout=timedelta(minutes=30),
        doc_md="AutoML PyCaret: setup -> compare_models -> finalize -> Registry -> Staging.",
    )

    validate = BashOperator(
        task_id="validate",
        bash_command=f"{PY} -m src.validate_model",
        cwd=CWD,
        execution_timeout=timedelta(minutes=10),
        doc_md="Champion vs Challenger на hold-out. Худшая модель -> Archived, задача падает.",
    )

    notify = BashOperator(
        task_id="notify",
        bash_command=f"{PY} -m src.notify",
        cwd=CWD,
        doc_md="Webhook MODEL_VERSION_TRANSITIONED_STAGE.",
    )

    wait_for_data >> check_drift >> drift_decided
    drift_decided >> [train_challenger, end_no_drift]
    train_challenger >> validate >> notify