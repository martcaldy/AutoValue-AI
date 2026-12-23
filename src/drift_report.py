"""Build the standalone monitoring report from a single completed run."""
import argparse
import base64
import json

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.drift import (KS_THRESHOLD, MILEAGE_SHIFT, P_VALUE_THRESHOLD,
                       PROTOCOL_VERSION, numeric_drift, simulate_mileage_drift)
from src.run_drift import REPORT_ROOT, load_sample
from src.splits import DIR, sha

LABELS = {"reference": "Эталон · IV кв. 2023", "control": "Контроль · IV кв. 2023",
          "current": "Архив · 2024", "synthetic": "Контроль + 50 000 км"}


def read_results(folder):
    results = {}
    for key in ("control", "current", "synthetic"):
        row = json.loads((folder / key / "metrics.json").read_text("utf8"))
        if row["run_id"] != folder.name or row["scenario"] != key:
            raise ValueError("Mixed run or scenario")
        if (row["protocol"] != PROTOCOL_VERSION or row["threshold_D"] != KS_THRESHOLD
                or row["threshold_p"] != P_VALUE_THRESHOLD
                or row["manifest_sha256"] != sha(DIR / "data_manifest.json")
                or row["synthetic"] != (key == "synthetic")
                or row["mileage_shift"] != (MILEAGE_SHIFT if row["synthetic"] else 0)):
            raise ValueError("Different protocol, manifest or simulation")
        results[key] = row
    return results


def curves(results):
    arrays = {}
    for key in ("reference", "control", "synthetic", "current"):
        if key == "synthetic":
            data = simulate_mileage_drift(control)
            if not data.annual_mileage.isna().equals(control.annual_mileage.isna()):
                raise ValueError("Missing values changed")
        else:
            _, data = load_sample(key)
        if key == "control":
            control = data
        arrays[key] = np.sort(data.km.to_numpy())
        if key == "reference":
            ref = data
            continue
        row = results[key]
        metrics = numeric_drift(ref.km, data.km)
        if (metrics["D"] != row["KS_statistic"] or metrics["p_value"] != row["p_value"]
                or metrics["drift"] != row["drift_detected"]
                or row["retraining_signal"] != (metrics["drift"] and key == "current")
                or len(data) != row["current_rows"] or len(ref) != row["reference_rows"]):
            raise ValueError("Invalid mileage decision")
        annual = next(x for x in row["numeric"] if x["feature"] == "annual_mileage")
        if annual != dict(numeric_drift(ref.annual_mileage, data.annual_mileage),
                          feature="annual_mileage"):
            raise ValueError("Annual mileage mismatch")
    return arrays


def chart(arrays, path):
    fig = Figure(figsize=(11.6, 5.0), layout="constrained")
    top, bottom = fig.subplots(2, sharex=True, height_ratios=[2.5, 1])
    grid = np.linspace(0, 500000, 5001)
    styles = [("#163654", "-", 3), ("#009985", "--", 2),
              ("#7751bd", ":", 2), ("#d05b20", "-", 2)]
    for k, (color, style, width) in zip(LABELS, styles):
        values = arrays[k]
        y = np.searchsorted(values, grid, side="right") * 100 / len(values)
        top.step(grid/1000, y, where="post", color=color, ls=style,
                 lw=width, label=LABELS[k])
        if k == "reference":
            base = y
        if k in ("control", "current"):
            bottom.step(grid/1000, y-base, where="post", label=LABELS[k],
                        color=color, ls=style, lw=1.5)
    for ax in (top, bottom):
        ax.set_xlim(0, 500)
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    top.legend(loc="lower right", frameon=False)
    top.set_ylabel("Накопленная доля, %")
    bottom.set_title("Отклонение контроля и 2024 года от эталона", loc="left", fontsize=11)
    bottom.set_ylabel("Разница, п. п.")
    bottom.set_xlabel("Пробег, тыс. км")
    fig.savefig(path, dpi=150)


def fmt(x, n=0):
    return f"{x:,.{n}f}".replace(",", " ").replace(".", ",")


def build(folder):
    results = read_results(folder)
    arrays = curves(results)
    image = folder / "mileage.png"
    chart(arrays, image)
    encoded = base64.b64encode(image.read_bytes()).decode()
    rows = []
    for key, r in results.items():
        p = r["p_value"]
        ptext = "≈ 0" if p == 0 else (f"{p:.3e}" if p < .001 else fmt(p, 6))
        status = "Обнаружен" if r["drift_detected"] else "Ниже порога"
        if r["synthetic"]:
            status += " · имитация"
        rows.append([LABELS[key], fmt(r["current_rows"]), fmt(r["KS_statistic"], 6),
                     ptext, status, "Да" if r["retraining_signal"] else "Нет"])
    frame = pd.DataFrame(rows, columns=["Сценарий", "Строк", "D", "p-value", "Дрейф", "Сигнал обучения"])
    frame.to_csv(folder / "decisions.csv", index=False, sep=";", encoding="utf-8-sig")
    price = results["current"]["price_analysis"]
    annual = next(x for x in results["synthetic"]["numeric"] if x["feature"] == "annual_mileage")
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AutoValue AI · Мониторинг пробега</title>
<style>body{{margin:0;background:#eff4f7;color:#163654;font:16px/1.5 'Segoe UI',sans-serif}}
main{{max-width:1080px;margin:22px auto;background:white;padding:3%;border-top:6px solid #008774}}
small,h2{{color:#006e61}}h1{{font-size:clamp(22px,3vw,34px);margin:8px 0}}
h2{{font-size:20px;margin:22px 0 6px}}table,img{{width:100%}}section{{overflow:auto}}
table{{border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{padding:10px;text-align:right;border-bottom:1px solid #dfe6ec}}
th:first-child,td:first-child{{text-align:left}}th{{background:#163654;color:white}}
tbody tr:last-child{{background:#fff3e9;color:#973d0b}}p{{margin:9px 0}}
@media print{{main{{margin:0;padding:0}}body{{font-size:12px}}img{{max-height:42vh;object-fit:contain}}}}</style>
<main><small>AUTOVALUE AI &nbsp; / &nbsp; МОНИТОРИНГ &nbsp; · &nbsp; {folder.name} &nbsp; · &nbsp; v{PROTOCOL_VERSION}</small>
<h1>Как изменился пробег автомобилей?</h1>
<p>Эталон — {fmt(len(arrays['reference']))} объявлений за октябрь–декабрь 2023 года.
Для сигнала нужны оба условия KS-теста строго по пробегу — D ≥ {fmt(KS_THRESHOLD,2)}
и p &lt; {fmt(P_VALUE_THRESHOLD,2)}. Обучение допускается только для исторической партии.</p>
<section>{frame.to_html(index=False, border=0)}</section>
<h2>Доля объявлений с пробегом до указанного значения</h2>
<img alt="Четыре распределения пробега и отклонения от эталона" src="data:image/png;base64,{encoded}">
<p>Верхний график ограничен 500 тыс. км. Для теста использованы все значения.
D для 2024 года соответствует максимальной разнице в {fmt(100*results['current']['KS_statistic'],3)} п. п.
При повторяющихся значениях пробега p-value приближённое. Знак ≈ 0 означает очень малое значение.</p>
<h2>Цена объявления — отдельный показатель</h2>
<p>Медиана в эталоне — {fmt(price['reference_median'])} ₽, за 2024 год — {fmt(price['current_median'])} ₽.
Состав объявлений и длительность периодов различаются. Изменение медианы не показывает,
насколько подорожал один и тот же автомобиль. Цены не входят в правило запуска.</p>
<h2>Проверка симуляции</h2>
<p>К пробегу копии контроля добавлено {fmt(MILEAGE_SHIFT)} км. Для {fmt(annual['current_missing'])}
автомобилей среднегодовой пробег остался неизвестен. По {fmt(annual['current_count'])} доступным
значениям D = {fmt(annual['D'],6)}. Сигнал обучения в симуляции отключён.</p></main></html>"""
    (folder / "report.html").write_text(html, encoding="utf8")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not args.run_id.isdigit():
        parser.error("Invalid run ID")
    build(REPORT_ROOT / args.run_id)

