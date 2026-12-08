# Автоматический retraining, AutoML и A/B тестирование

Домашнее задание по курсу «Бизнес-применение МО» (УрФУ / Нетология).
Магистратура «Прикладной искусственный интеллект».

## Что реализовано

Сквозной production-пайплайн ML-модели кредитного скоринга (credit-g, OpenML id=31):

1. **Мониторинг data drift** (этап 1): PSI + KS-тест между reference и current данными. При PSI > 0.2 следующая задача в DAG запускает переобучение.
2. **AutoML через PyCaret** (этап 2): `setup(log_experiment=True)` -> `compare_models` -> `finalize_model`. Все эксперименты логируются в MLflow.
3. **Регистрация в MLflow Model Registry** (этап 3): новая модель получает стадию Staging, champion остаётся в Production.
4. **A/B роутер на Flask** (этап 4): sticky-роутинг по хэшу user_id, динамическая доля трафика без рестарта, логирование каждого запроса, приём webhook из Registry.
5. **Анализ результатов** (этап 5): ML-метрики, chi-square, t-тест Уэлча, power analysis, итоговое решение (PROMOTE / ROLLBACK / EXTEND).
6. **Rollback-сценарий**: перевод challenger в Archived, мгновенный откат 100% трафика на champion.

## Итог эксперимента

Challenger улучшил ML-метрику (ROC-AUC 0.7172 -> 0.7505), но ухудшил бизнес-метрику
(прибыль на заявку 0.1401 -> 0.0145). Разница значима: t-тест Уэлча p=0.0084.
Вердикт: **ROLLBACK**. Challenger отправлен в Archived, champion остался в Production.

Это прямая иллюстрация тезиса лекции: «улучшение ML-метрики не всегда означает рост прибыли».

## Стек

- Python 3.11
- PyCaret 3.3.2, scikit-learn 1.4.2
- MLflow 2.16.0 (ветка 2.x — в 3.x убрали стадии Staging/Production)
- Apache Airflow 2.10.5 в Docker
- Flask + waitress (A/B роутер)
- scipy (PSI, KS-тест), statsmodels (power analysis), matplotlib

## Структура проекта

```
ml_retrain_hw/
├── dags/retraining_dag.py       # Airflow DAG: сенсор -> дрифт -> AutoML -> валидация -> notify
├── src/
│   ├── config.py                # Единая конфигурация из .env + автоопределение контейнера
│   ├── prepare_data.py          # reference/current/holdout + симуляция дрифта
│   ├── check_drift.py           # PSI + KS-тест, отчёты в reports/
│   ├── train_automl.py          # PyCaret AutoML + регистрация в MLflow Registry
│   ├── validate_model.py        # Champion vs Challenger на hold-out
│   ├── notify.py                # Webhook-уведомление о переходе в Staging
│   ├── ab_router.py             # Flask A/B роутер (sticky routing, /traffic, /webhook)
│   ├── simulate_traffic.py      # Симуляция production-трафика
│   ├── collect_feedback.py      # Feedback loop: предсказания + ground truth
│   ├── analyze_ab.py            # Статистический анализ A/B + power analysis
│   ├── rollback.py              # Rollback-сценарий через Registry
│   └── evaluation.py            # Единый расчёт ML- и бизнес-метрик
├── Dockerfile                   # Образ Airflow + отдельное ML-окружение + libgomp1
├── docker-compose.yml           # Запуск Airflow, тома, host.docker.internal
├── requirements.txt             # Зависимости хостового окружения
├── .env                         # Конфигурация (пороги, доли трафика, URI)
├── screenshots/                 # 27 скриншотов работы пайплайна
├── data/                        # reference.csv, current.csv, holdout.csv (gitignore)
├── reports/                     # drift_report.html, validation.json, ab_report.md, ab_charts.png
└── logs/                        # ab_logs.csv, truth.csv, feedback.csv, notifications.log
```

## Как воспроизвести

### 1. Окружение

```bash
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Данные и детекция дрифта

```bash
python -m src.prepare_data
python -m src.check_drift            # боевой прогон: DRIFT DETECTED
python -m src.check_drift --control  # контрольный: NO DRIFT
```

### 3. MLflow-сервер (отдельный терминал, держать открытым)

```bash
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:///mlflow.db \
  --artifacts-destination ./mlartifacts
```

### 4. Обучение champion

```bash
python -m src.train_automl --role champion
```

Результат: `CreditScoringModel` v1 со стадией **Production**.

### 5. Airflow в Docker

```bash
docker compose build
docker compose up -d
```

Открыть `http://localhost:8080` (admin/admin), выбрать DAG `retraining_pipeline`,
нажать «Trigger DAG». Ожидать 4-8 минут до зелёного графа.

### 6. A/B роутер и эксперимент (отдельный терминал)

```bash
python -m src.ab_router
python -m src.simulate_traffic --n 2000
python -m src.collect_feedback
python -m src.analyze_ab
```

### 7. Rollback

```bash
python -m src.rollback
```

## Ключевые решения и нюансы

- **Два Python-окружения в одном контейнере.** Airflow и PyCaret имеют несовместимые
  пины Flask/SQLAlchemy. Airflow живёт в системном Python, ML-задачи запускаются
  через `/opt/airflow/mlvenv/bin/python` (см. `Dockerfile` и `dags/retraining_dag.py`).
- **`libgomp1` в Dockerfile.** LightGBM линкуется с OpenMP-рантаймом динамически;
  в slim-образе Debian его нет, поэтому PyCaret молча исключал LightGBM из перебора.
  На Windows та же проблема не проявлялась (там DLL со статическим OpenMP).
- **Автоопределение контейнера в `config.py`.** `127.0.0.1` внутри Docker указывает
  на сам контейнер. При запуске в контейнере адреса подменяются на
  `host.docker.internal`, на хосте остаются без изменений. Один код для двух сред.
- **Фиксация версий в `requirements.txt`.** PyCaret 3.3.2 несовместим с MLflow >= 2.17
  (внутренний API `_active_run_stack` стал потокобезопасным, open issue pycaret#4100).
  MLflow 2.x несовместим с SQLAlchemy 2.1 (импортирует удалённый класс).
  Оба бага воспроизведены и задокументированы.
- **PSI: группировка редких категорий + сглаживание Джеффриса.** На выборках 250-500
  строк PSI смещён вверх, а редкая категория, попавшая только в одну выборку, давала
  ложное срабатывание триггера (PSI=0.264 при отсутствии дрифта). После схлопывания
  уровней с долей < 5% в OTHER и сглаживания частот ложноположительные срабатывания
  исчезли.
- **Human-in-the-loop на этапе Deploy.** Переход Staging -> Production не автоматизирован
  в DAG: он выполняется только после A/B теста на реальном трафике. Цена ошибки
  в кредитном скоринге высока.
- **Webhook реагирует на любое событие смены стадии.** Изначально обработчик роутера
  перечитывал Registry только при переходе в Staging, из-за чего rollback (переход
  в Archived) не применялся и часть трафика продолжала идти на уже архивированную
  модель. Исправлено: `load_models()` вызывается при любом событии.
- **Идемпотентность rollback.** Скрипт корректно работает повторно: если challenger
  уже в Archived, он фиксирует состояние и всё равно проверяет, что трафик идёт
  champion.

## Скриншоты работы пайплайна

| № | Файл | Что показывает |
|---|---|---|
| 01 | drift.png | PSI-отчёт: дрифт в 3 признаках, DRIFT DETECTED |
| 02 | no_drift.png | Контрольный прогон: дрифта нет, NO DRIFT |
| 03 | mlflow_runs.png | 16 экспериментов AutoML с метриками |
| 04 | registry_v1.png | Champion v1 в стадии Production |
| 05 | champion_run.png | Страница run: параметры, метрики, связь с Registry |
| 06 | dag_graph.png | Граф DAG из 7 задач |
| 07 | dag_doc.png | Код DAG и документация этапов |
| 08 | dag_running.png | Прогон DAG в процессе |
| 09 | task_logs.png | Логи train_challenger из контейнера |
| 10 | dag_success.png | Финальный граф: все задачи success, end_no_drift skipped |
| 11 | registry_v2_staging.png | Challenger v2 в стадии Staging |
| 12 | webhook_log.png | Аудит-лог MODEL_VERSION_TRANSITIONED_STAGE |
| 13 | router_predict.png | Sticky-роутинг: один user_id -> один variant |
| 14 | router_traffic.png | Динамическая смена доли трафика без рестарта |
| 15 | router_stats.png | Сводка /stats по группам |
| 16 | ab_logs_csv.png | Лог запросов: request_id, variant, version, proba, latency |
| 17 | traffic_run.png | Симуляция 2000 production-запросов |
| 18 | feedback_summary.png | Feedback loop: A/B сводка по прибылям |
| 19 | feedback_csv.png | feedback.csv: предсказание + ground truth + profit |
| 20 | ab_underpowered.png | Первый анализ: p=0.0625, вердикт EXTEND |
| 21 | ab_final.png | Второй анализ: p=0.0084, вердикт ROLLBACK |
| 22 | ab_report.png | Отчёт ab_report.md |
| 23 | ab_charts.png | ROC-кривые и прибыль с 95% CI |
| 24 | rollback_console.png | Консоль rollback: 100% трафика на champion |
| 25 | registry_after_rollback.png | Registry: v1 Production, v2 Archived |
| 26 | router_after_rollback.png | Роутер: только variant A, traffic_b=0.0 |

## Безопасность и конфигурация

Секретов в проекте нет, поэтому `.env` коммитится открыто — там только учебные
параметры (пороги PSI, доля трафика, порты, URI). При наличии токенов файл был бы
исключён через `.gitignore`, а в репозиторий добавлен `.env.example`.

`data/`, `reports/`, `logs/`, `models/`, `mlartifacts/` исключены из версионирования:
всё восстанавливается запуском пайплайна. `screenshots/` намеренно включены —
это доказательная база работы.

