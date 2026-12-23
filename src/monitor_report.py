"""Render Airflow evidence from saved run metadata and PyCaret outputs."""
import json
from html import escape
from pathlib import Path
from datetime import datetime

OUT = Path(__file__).resolve().parents[1]/"docs/reports/monitor/jan25-v1"


def load(name):
    return json.loads((OUT/(name+".json")).read_text("utf-8-sig"))


def scenario(file,title):
    run = load(file)
    tasks = {t["task_id"]:t for t in run["tasks"]}
    if run["state"]!="success" or tasks[file]["state"]!="success":
        raise ValueError("Expected a completed run")
    check = tasks["check_drift"]["result"]
    names = ["check_inputs","check_drift","drift_decision",file]
    if file=="pycaret_train":
        names += ["quality_gate",tasks["quality_gate"]["result"]]
    names.append("finish")
    if any(tasks[k]["state"]!="success" for k in names):
        raise ValueError("Incomplete path")
    path = " → ".join("<b>"+escape(n)+"</b>" for n in names)
    elapsed = datetime.fromisoformat(run["end_date"])-datetime.fromisoformat(run["start_date"])
    return f"""<section><small>{title} · {elapsed.total_seconds():.1f} с</small>
    <h2>D = {check['D']:.6f} · {"дрейф обнаружен" if check["drift"] else "дрейфа нет"}</h2>
    <div>{path}</div><a href="{file}.json">{escape(run["run_id"])}</a></section>"""


def main():
    fit = load("comparison")
    groups = dict(fit["metrics"])
    groups["Production v2"] = fit["production_metrics"]
    lines = ""
    for name,m in sorted(groups.items(), key=lambda item:item[1]["MAE"]):
        css = "winner" if name==fit["winner"] else ""
        lines+=f"""<tr class="{css}"><td>{escape(name)}</td><td>{m["MAE"]:,.0f}</td>
        <td>{m["RMSE"]:,.0f}</td><td>{m["R2"]:.3f}</td><td>{m["MedAPE"]:.2f}%</td>
        <td>{m["HitRate_15"]:.2f}%</td></tr>"""
    status = "Кандидат не прошёл проверку MAE"
    if fit["quality_pass"]:
        v = load("staging")
        if v["sha256"]!=fit["sha256"] or v["max_diff"]>.01:
            raise ValueError("Registry mismatch")
        status = f'{escape(v["winner"])} · версия {v["version"]} в Staging'
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AutoValue AI · Переобучение</title><style>
body{{background:#edf3f6;color:#152d44;font:17px/1.5 Segoe UI,Arial,sans-serif;max-width:1060px;margin:24px auto;padding:0 12px}}
header,section,article{{background:white;padding:20px 24px;border-radius:16px}}
header{{background:#112e45;color:white}}h1,h2,p{{margin:6px 0}}small{{letter-spacing:1px;font-weight:700}}
header small{{color:#84e7d6}}main{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}}
div{{line-height:2.2}}b{{background:#ddf4ed;border-radius:6px;padding:4px;color:#075849}}
a{{color:#07577a;font-size:15px;overflow-wrap:anywhere}}article{{overflow:auto}}
table{{width:100%;border-collapse:collapse;margin:12px 0}}td,th{{text-align:right;padding:8px;border-bottom:1px solid #ddd}}
td:first-child,th:first-child{{text-align:left}}.winner{{background:#ddf4ed;font-weight:700}}
@media(max-width:760px){{main{{display:block}}section{{margin:12px 0}}}}</style>
<header><small>AUTOVALUE AI　 /　 AIRFLOW　 /　 car_monitor_retrain</small>
<h1>{status}</h1><p>Версия 2 остаётся в Production. Выполненные задачи показаны зелёным.</p></header>
<main>{scenario("no_drift","Контроль")}{scenario("pycaret_train","Копия контроля +50 000 км")}</main>
<article><h2>PyCaret · сравнение на феврале 2025 года</h2>
<p>Январь · 106 314 объявлений для обучения. Февраль · 100 881 для валидации.</p>
<table><tr><th>Модель</th><th>MAE, ₽</th><th>RMSE, ₽</th><th>R²</th><th>MedAPE</th><th>В пределах ±15%</th></tr>
{lines}</table>
<p>Ветка обучения открывается при D ≥ 0,10 и p &lt; 0,01. Сдвиг касается только проверки пробега. Модели обучены на исходных данных января. Допуск в Staging требует меньшей MAE, чем у v2, и успешной проверки загрузки.</p>
<p>Февраль уже использовался для исследований. Для решения о выпуске кандидата потребуется отдельный A/B-тест.</p>
<a href="comparison.json">Метрики</a> · <a href="cv.csv">Таблица PyCaret</a> ·
<a href="http://127.0.0.1:8095/dags/car_monitor_retrain/grid">Airflow</a> ·
<a href="http://127.0.0.1:5055/#/models/car-price-rub">MLflow</a></article></html>"""
    (OUT/"report.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    main()
