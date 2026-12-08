"""Детекция data drift: PSI + KS-тест (этап 1 задания).

Правило триггера: максимальный PSI по признакам > PSI_THRESHOLD (0.2) -> переобучение.
Результат: reports/drift_report.json (читает задача ветвления в Airflow DAG)
и reports/drift_report.html (для отчёта и презентации).

PSI = sum((q - p) * ln(q / p)), где p — доли эталона, q — доли текущих данных.

Два нюанса корректности расчёта на малых выборках:
1. Редкие категории (доля < PSI_MIN_CATEGORY_SHARE в эталоне) объединяются в OTHER.
   Иначе категория, случайно отсутствующая в одной из выборок, даёт огромный
   вклад в PSI и ложное срабатывание триггера.
2. Вместо обрезки нулевых частот до epsilon применяется аддитивное сглаживание
   (count + 0.5) / (n + 0.5 * k) — поправка Джеффриса, стандартный приём.
"""
import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats

from src import config


def _proportions(counts) -> np.ndarray:
    """Доли с аддитивным сглаживанием: нулевых частот не бывает."""
    counts = np.asarray(counts, dtype=float)
    k = len(counts)
    return (counts + 0.5) / (counts.sum() + 0.5 * k)


def psi_numeric(reference: pd.Series, current: pd.Series) -> float:
    """PSI по числовому признаку: бины — квантили эталона, крайние открытые."""
    ref = reference.dropna().to_numpy(dtype=float)
    cur = current.dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, config.PSI_BINS + 1)))
    if len(edges) < 3:                      # признак почти константа
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = _proportions(np.histogram(ref, bins=edges)[0])
    q = _proportions(np.histogram(cur, bins=edges)[0])
    return float(np.sum((q - p) * np.log(q / p)))


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    """PSI по категориальному признаку с группировкой редких уровней в OTHER."""
    ref, cur = reference.astype(str), current.astype(str)
    share = ref.value_counts(normalize=True)
    rare = set(share[share < config.PSI_MIN_CATEGORY_SHARE].index)
    ref = ref.where(~ref.isin(rare), "OTHER")
    cur = cur.where(~cur.isin(rare), "OTHER")   # редкие и невиданные ранее уровни
    cats = sorted(set(ref) | set(cur))
    p = _proportions([ref.eq(c).sum() for c in cats])
    q = _proportions([cur.eq(c).sum() for c in cats])
    return float(np.sum((q - p) * np.log(q / p)))


def build_report(ref: pd.DataFrame, cur: pd.DataFrame) -> dict:
    features = []
    for col in ref.columns:
        if col == config.TARGET:
            continue
        if pd.api.types.is_numeric_dtype(ref[col]):
            value = psi_numeric(ref[col], cur[col])
            _, p_value = stats.ks_2samp(ref[col].dropna(), cur[col].dropna())
            kind = "numeric"
        else:
            value = psi_categorical(ref[col], cur[col])
            p_value = None                  # KS применим только к числовым
            kind = "categorical"
        features.append({
            "feature": col,
            "type": kind,
            "psi": round(value, 4),
            "ks_pvalue": None if p_value is None else float(f"{p_value:.3e}"),
            "drift": bool(value > config.PSI_THRESHOLD),
        })
    max_psi = max(f["psi"] for f in features)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_reference": int(len(ref)),
        "n_current": int(len(cur)),
        "psi_threshold": config.PSI_THRESHOLD,
        "psi_bins": config.PSI_BINS,
        "min_category_share": config.PSI_MIN_CATEGORY_SHARE,
        "max_psi": round(max_psi, 4),
        "n_drifted_features": sum(f["drift"] for f in features),
        "n_features": len(features),
        "drift_detected": bool(max_psi > config.PSI_THRESHOLD),
        "features": features,
    }


def save_html(report: dict, path):
    rows = ""
    for f in report["features"]:
        color = "#ffd6d6" if f["drift"] else "#e8f5e9"
        ks = "—" if f["ks_pvalue"] is None else f"{f['ks_pvalue']:.2e}"
        flag = "ДА" if f["drift"] else "нет"
        rows += (f"<tr style='background:{color}'><td>{f['feature']}</td><td>{f['type']}</td>"
                 f"<td>{f['psi']:.3f}</td><td>{ks}</td><td>{flag}</td></tr>")
    verdict = ("DRIFT DETECTED — запускаем переобучение"
               if report["drift_detected"] else "NO DRIFT — переобучение не требуется")
    html = f"""<html><head><meta charset="utf-8"><title>Drift report</title>
<style>body{{font-family:Segoe UI,Arial;margin:32px}}table{{border-collapse:collapse}}
td,th{{border:1px solid #ccc;padding:6px 12px;font-size:14px}}th{{background:#2c3e50;color:#fff}}
small{{color:#555}}</style>
</head><body>
<h2>Data drift report (PSI + KS-тест)</h2>
<p>Эталон: {report['n_reference']} строк, текущие данные: {report['n_current']} строк.
Порог PSI = {report['psi_threshold']}. Время расчёта (UTC): {report['timestamp']}</p>
<p><small>Числовые признаки: {report['psi_bins']} бинов по квантилям эталона.
Категориальные: уровни с долей менее {report['min_category_share']:.0%} в эталоне объединены в OTHER.
Частоты сглажены поправкой Джеффриса (+0.5), чтобы пустые бины не завышали PSI.</small></p>
<h3>Максимальный PSI = {report['max_psi']:.3f}. Признаков с дрифтом: {report['n_drifted_features']} из {report['n_features']}</h3>
<h3>Решение: {verdict}</h3>
<table><tr><th>Признак</th><th>Тип</th><th>PSI</th><th>KS p-value</th><th>PSI выше порога</th></tr>{rows}</table>
</body></html>"""
    path.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default=None, help="путь к текущим данным")
    parser.add_argument("--control", action="store_true",
                        help="контрольный прогон: две половины эталона, дрифта быть не должно")
    args = parser.parse_args()

    ref = pd.read_csv(config.DATA_DIR / "reference.csv")
    if args.control:
        half = ref.sample(frac=0.5, random_state=config.RANDOM_STATE)
        cur, suffix = ref.drop(half.index), "_control"
        ref = half
    else:
        cur = pd.read_csv(args.current or (config.DATA_DIR / "current.csv"))
        suffix = ""

    report = build_report(ref, cur)
    json_path = config.REPORTS_DIR / f"drift_report{suffix}.json"
    html_path = config.REPORTS_DIR / f"drift_report{suffix}.html"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    save_html(report, html_path)

    print(f"Проверено признаков: {report['n_features']}, из них с PSI > {config.PSI_THRESHOLD}: "
          f"{report['n_drifted_features']}")
    for f in sorted(report["features"], key=lambda x: -x["psi"])[:5]:
        print(f"   {f['feature']:22s} PSI = {f['psi']:.3f}")
    print(f"MAX_PSI={report['max_psi']} DRIFT_DETECTED={report['drift_detected']}")
    print(f"Отчёт: {html_path}")


if __name__ == "__main__":
    main()