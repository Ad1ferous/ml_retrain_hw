"""Подготовка учебного стенда: эталон, текущие данные с дрифтом, hold-out.

Датасет: credit-g (German Credit, OpenML id=31), 1000 заявок, 20 признаков.
Целевая переменная class: good -> 1 (кредит вернётся), bad -> 0 (дефолт).

Разбиение без пересечений:
    reference (500) -> обучение champion и эталон для детекции дрифта
    current   (250) -> "новые" данные с дрифтом, на них переобучаем challenger
    holdout   (250) -> отложенная выборка с дрифтом: валидация и A/B трафик

Дрифт = сдвиг числовых признаков при сохранении исходных меток,
то есть одновременно data drift (сдвиг P(X)) и concept drift (сдвиг P(Y|X)).
"""
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src import config

DRIFT_SHIFTS = {"age": 12.0, "duration": 12.0}   # прибавляем
DRIFT_SCALES = {"credit_amount": 1.8}            # умножаем


def apply_drift(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, shift in DRIFT_SHIFTS.items():
        out[col] = out[col].astype(float) + shift
    for col, scale in DRIFT_SCALES.items():
        out[col] = (out[col].astype(float) * scale).round(1)
    return out


def main():
    print("1. Загрузка credit-g с OpenML (нужен интернет, только один раз)...")
    df = fetch_openml(data_id=31, as_frame=True, parser="auto").frame
    df["class"] = df["class"].astype(str).map({"good": 1, "bad": 0}).astype(int)
    # категориальные признаки -> обычные строки, чтобы CSV одинаково читался
    # и на Windows, и внутри контейнера Airflow
    for col in df.select_dtypes(include=["category"]).columns:
        df[col] = df[col].astype(str)
    print(f"   Загружено {len(df)} строк, признаков: {df.shape[1] - 1}")

    print("2. Разбиение на reference / current / holdout...")
    ref, rest = train_test_split(
        df, test_size=0.5, random_state=config.RANDOM_STATE, stratify=df["class"]
    )
    curr, hold = train_test_split(
        rest, test_size=0.5, random_state=config.RANDOM_STATE, stratify=rest["class"]
    )

    print("3. Симуляция дрифта в current и holdout...")
    curr = apply_drift(curr)
    hold = apply_drift(hold)

    print("4. Сохранение...")
    for name, part in [("reference", ref), ("current", curr), ("holdout", hold)]:
        path = config.DATA_DIR / f"{name}.csv"
        part.to_csv(path, index=False)
        print(f"   {name:10s} {len(part):4d} строк, доля good = {part['class'].mean():.2f} -> {path.name}")

    print("Готово. Данные лежат в data/.")


if __name__ == "__main__":
    main()