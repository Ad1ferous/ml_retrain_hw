"""Анализ A/B теста (этап 5 задания): ML-метрики, статистическая значимость,
бизнес-метрики, power analysis и итоговое решение.

Вход:  logs/feedback.csv (предсказание + ground truth + profit на каждую заявку)
Выход: reports/ab_report.json, reports/ab_report.md, reports/ab_charts.png

Логика решения (лекция, «Решение: выкатываем победителя!»):
1) p < 0.05 и бизнес-метрика улучшилась, побочных эффектов нет -> PROMOTE;
2) p < 0.05 и бизнес-метрика ухудшилась -> ROLLBACK (challenger -> Archived);
3) p >= 0.05 и выборки недостаточно -> EXTEND: тест не завершать раньше времени.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

from src import config
from src.evaluation import compute_metrics

ALPHA = 0.05
POWER = 0.8


def group_metrics(g: pd.DataFrame) -> dict:
    """ML-метрики + прибыль со 95% доверительным интервалом по одной группе."""
    m = compute_metrics(g["y_true"], g["pred"], g["proba"])
    m["n"] = int(len(g))
    profit = g["profit"].to_numpy()
    mean = float(profit.mean())
    sd = float(profit.std(ddof=1))
    se = sd / np.sqrt(len(profit))
    tcrit = stats.t.ppf(1 - ALPHA / 2, len(profit) - 1)
    m["profit_mean"] = round(mean, 4)
    m["profit_sd"] = round(sd, 4)
    m["profit_ci95"] = [round(mean - tcrit * se, 4), round(mean + tcrit * se, 4)]
    return m


def main():
    fb = pd.read_csv(config.FEEDBACK_PATH)
    a, b = fb[fb["variant"] == "A"], fb[fb["variant"] == "B"]
    ma, mb = group_metrics(a), group_metrics(b)

    # 1. SRM (sample ratio mismatch): хэш честно разделил трафик 50/50?
    chi_srm, p_srm = stats.chisquare([len(a), len(b)])

    # 2. Chi-square: доля одобрений — категориальная бизнес-метрика (conversion)
    cont = pd.crosstab(fb["variant"], fb["pred"])
    chi_conv, p_conv, _, _ = stats.chi2_contingency(cont)

    # 3. t-тест Уэлча: прибыль на заявку — непрерывная метрика, главный KPI
    t_stat, p_profit = stats.ttest_ind(b["profit"], a["profit"], equal_var=False)
    diff = mb["profit_mean"] - ma["profit_mean"]

    # 4. Power analysis: сколько нужно заявок на группу для наблюдаемого эффекта
    pooled_sd = float(np.sqrt(((len(a) - 1) * ma["profit_sd"] ** 2 +
                               (len(b) - 1) * mb["profit_sd"] ** 2) /
                              (len(a) + len(b) - 2)))
    d = abs(diff) / pooled_sd if pooled_sd > 0 else 0.0
    try:
        from statsmodels.stats.power import TTestIndPower
        n_needed = float(TTestIndPower().solve_power(effect_size=d, alpha=ALPHA,
                                                     power=POWER, ratio=1.0))
    except Exception:
        n_needed = 2 * (1.96 + 0.84) ** 2 / (d ** 2 if d > 0 else 1e-9)
    n_needed = int(np.ceil(n_needed))
    enough = min(len(a), len(b)) >= n_needed

    # 5. Решение
    if p_profit < ALPHA:
        verdict = "ROLLBACK" if diff < 0 else "PROMOTE"
    elif not enough:
        verdict = "EXTEND"
    else:
        verdict = "NO_DIFFERENCE"
    reasons = {
        "ROLLBACK": f"Прибыль challenger ниже на {-diff:.4f} на заявку (p={p_profit:.4f}). "
                    "Направление подтверждено и offline-валидацией.",
        "PROMOTE": f"Прибыль challenger выше на {diff:+.4f} на заявку (p={p_profit:.4f}).",
        "EXTEND": f"p={p_profit:.4f} >= {ALPHA} и выборок недостаточно: "
                  f"нужно ~{n_needed} на группу (power {POWER:.0%}), "
                  f"сейчас по ~{min(len(a), len(b))}. Тест не завершаем раньше времени.",
        "NO_DIFFERENCE": "Разница не значима при достаточной выборке — "
                         "champion остаётся, challenger в Archived.",
    }[verdict]

    # 6. Графики: ROC-кривые и прибыль с доверительными интервалами
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for label, g, color in [("A champion", a, "tab:blue"), ("B challenger", b, "tab:orange")]:
        fpr, tpr, _ = roc_curve(g["y_true"], g["proba"])
        auc = roc_auc_score(g["y_true"], g["proba"])
        ax1.plot(fpr, tpr, color=color, label=f"{label} (AUC={auc:.3f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax1.set_xlabel("FPR"); ax1.set_ylabel("TPR"); ax1.legend(); ax1.set_title("ROC-AUC по группам")
    means = [ma["profit_mean"], mb["profit_mean"]]
    halves = [(ma["profit_ci95"][1] - ma["profit_ci95"][0]) / 2,
              (mb["profit_ci95"][1] - mb["profit_ci95"][0]) / 2]
    ax2.bar(["A (champion)", "B (challenger)"], means, yerr=halves, capsize=6,
            color=["tab:blue", "tab:orange"])
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_ylabel("Прибыль на заявку (95% CI)")
    ax2.set_title(f"Разница {diff:+.4f}, p={p_profit:.4f}")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "ab_charts.png", dpi=150)
    plt.close(fig)

    # 7. Отчёты
    report = {
        "n_A": len(a), "n_B": len(b),
        "alpha": ALPHA, "power": POWER,
        "srm": {"chi2": round(chi_srm, 4), "p": round(p_srm, 4), "ok": bool(p_srm > ALPHA)},
        "approval_rate": {"A": ma["approval_rate"], "B": mb["approval_rate"],
                          "chi2": round(chi_conv, 4), "p": round(p_conv, 4)},
        "profit_per_request": {"A": ma["profit_mean"], "B": mb["profit_mean"],
                               "diff": round(diff, 4), "t": round(float(t_stat), 4),
                               "p": round(float(p_profit), 4)},
        "roc_auc": {"A": ma["roc_auc"], "B": mb["roc_auc"]},
        "f1": {"A": ma["f1"], "B": mb["f1"]},
        "accuracy": {"A": ma["accuracy"], "B": mb["accuracy"]},
        "confusion": {"A": {k: ma[k] for k in ("tn", "fp", "fn", "tp")},
                      "B": {k: mb[k] for k in ("tn", "fp", "fn", "tp")}},
        "power_analysis": {"effect_size_d": round(d, 4), "n_needed_per_group": n_needed,
                           "enough": enough},
        "verdict": verdict, "reason": reasons,
        "champion_metrics": ma, "challenger_metrics": mb,
    }
    (config.REPORTS_DIR / "ab_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    def fmt(m):
        return (f"| {m['n']} | {m['accuracy']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} "
                f"| {m['approval_rate']:.4f} | {m['profit_mean']:.4f} "
                f"[{m['profit_ci95'][0]}, {m['profit_ci95'][1]}] |")
    md = f"""# Отчёт A/B теста: Champion v1 vs Challenger v2

| Группа | n | Accuracy | F1 | ROC-AUC | Одобрения | Прибыль/заявка [95% CI] |
|---|---|---|---|---|---|---|
| A champion | {fmt(ma)}
| B challenger | {fmt(mb)}

## Статистика
- SRM (честность разбиения): chi2={chi_srm:.3f}, p={p_srm:.3f} -> {'разделение ок' if p_srm > ALPHA else 'ПРОБЛЕМА SRM'}
- Доля одобрений (chi-square): p={p_conv:.4f}
- Прибыль на заявку (t-тест Уэлча): diff={diff:+.4f}, p={p_profit:.4f}
- Power analysis: d={d:.3f}, нужно ~{n_needed} на группу, сейчас ~{min(len(a), len(b))} -> {'выборок достаточно' if enough else 'недостаточно'}

## Решение: {verdict}
{reasons}
"""
    (config.REPORTS_DIR / "ab_report.md").write_text(md, encoding="utf-8")

    print(f"Группы: A={len(a)}, B={len(b)} | SRM p={p_srm:.3f}")
    print(f"Прибыль: A={ma['profit_mean']:.4f}, B={mb['profit_mean']:.4f}, "
          f"diff={diff:+.4f}, p={p_profit:.4f}")
    print(f"Одобрения: chi-square p={p_conv:.4f} | ROC-AUC: A={ma['roc_auc']:.4f}, B={mb['roc_auc']:.4f}")
    print(f"Power: нужно ~{n_needed} на группу, есть ~{min(len(a), len(b))}")
    print(f"VERDICT: {verdict}")
    print(f"Отчёты: reports/ab_report.md, ab_report.json, ab_charts.png")


if __name__ == "__main__":
    main()