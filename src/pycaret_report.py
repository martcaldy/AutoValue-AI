"""Verify a completed local PyCaret run in a fresh process and build its report."""
import argparse
import base64
import json
import re

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

from src.persistence import validation, write_json
from src.pycaret_compare import forecast, eligible, select_best
from src.splits import ROOT, sha
from src.train_mlp import score


def verify(run):
    from pycaret.regression import RegressionExperiment
    if not re.fullmatch(r"run_\d{8}_\d{6}_\d{6}", run):
        raise ValueError("Invalid run ID")
    folder = ROOT / "docs/reports/pycaret" / run
    info = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
    model = ROOT / "models/pycaret" / run / "winner.pkl"
    file = ROOT / "artifacts/pycaret" / run / "predictions.parquet"
    if (info["run"] != run or sha(model) != info["model_sha256"] or
            sha(file) != info["predictions_sha256"] or
            sha(ROOT / "requirements-pycaret.lock") != info["lock_sha256"]):
        raise ValueError("Run or hash mismatch")
    pred = pd.read_parquet(file)
    keys, x, y = validation()
    y = np.asarray(y).reshape(-1)
    if not (np.array_equal(keys["id"].to_numpy(), pred.id) and np.array_equal(y, pred.actual)):
        raise ValueError("Different validation rows")
    for name, expected in info["validation"].items():
        values = pred[name].to_numpy()
        if not eligible(values, len(y)):
            raise ValueError(name)
        observed = score(y, values)
        for field, value in expected.items():
            if not np.isclose(value, observed[field], rtol=1e-10):
                raise ValueError((name, field))
    winner = select_best(info["validation"])
    if winner != info["winner"]:
        raise ValueError("Wrong winner")
    exp = RegressionExperiment()
    loaded = exp.load_model(str(model.with_suffix("")), verbose=False)
    values = forecast(exp, loaded, x.to_pandas())
    delta = float(np.max(np.abs(values - pred[winner].to_numpy())))
    if not eligible(values, len(y)) or delta > .01:
        raise ValueError("Prediction mismatch")
    write_json(folder / "verification.json", dict(run=run, checked_rows=len(y),
               winner=winner, max_reload_diff_rub=delta, sha256=sha(model)))
    render(folder, info)
    print(folder, winner, delta)


def render(folder, info):
    cv = pd.read_csv(folder / "cv.csv").set_index("Candidate")
    frame = pd.DataFrame(info["validation"]).T.sort_values("MAE")
    frame.to_csv(folder / "validation.csv", index_label="Model")
    names = list(frame.index)
    fig = Figure(figsize=(12, 4.2), layout="constrained", facecolor="#f4f7fb")
    axes = fig.subplots(1, 2)
    for ax, key, title, divisor, unit in zip(
            axes, ["MAE", "HitRate_15"], ["Средняя абсолютная ошибка", "Попадания в ±15%"],
            [1000, 1], [" тыс. ₽", "%"]):
        vals = frame[key] / divisor
        bars = ax.barh(names, vals, height=.52, color=["#007f74"] + ["#5474a1"]*(len(names)-1))
        ax.bar_label(bars, labels=[f"{x:.2f}{unit}" for x in vals], padding=5)
        ax.set_xlim(0, vals.max()*1.4)
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.set_title(title, pad=14)
        ax.set_xticks([])
        ax.tick_params(length=0)
    fig.suptitle("AutoValue AI   /   Валидация · январь–февраль 2025", fontsize=16)
    png = folder / "comparison.png"
    fig.savefig(png, dpi=150)
    image = base64.b64encode(png.read_bytes()).decode()
    fields = ["MAE", "RMSE", "R2", "MedAPE", "HitRate_15", "Bias", "UnderpredictionRate"]
    summary = frame[fields].copy()
    summary.columns = ["MAE, ₽", "RMSE, ₽", "R²", "MedAPE, %", "±15%, %", "Смещение, ₽", "Занижено, %"]
    timeline = pd.DataFrame({"Два окна CV": cv.MAE,
                             "Сентябрь 2023": pd.DataFrame(info["september"]).T.MAE,
                             "Янв–фев 2025": frame.MAE})
    def table(data):
        return data.rename_axis(None).to_html(float_format=lambda n: f"{n:,.3f}".replace(",", " "))
    (folder / "report.html").write_text(f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<title>AutoValue AI · PyCaret</title><style>body{{max-width:1130px;margin:35px auto;
padding:0 18px;color:#153550;font:17px/1.45 Segoe UI,sans-serif}}h2{{color:#00776e}}
img,table{{width:100%}}table{{border-collapse:collapse;font-size:15px}}
td,th{{text-align:right;padding:9px;border-bottom:1px solid #ccd9de}}tr:nth-child(odd)
{{background:#f4f7fb}}small{{color:#48627c}}</style>
<small>AutoValue AI · PyCaret 3.3.2 · {info['run']}</small>
<h1>Минимальная MAE на валидации у {info['winner']}</h1>
<p>Обучение на 100 000 объявлениях за январь–сентябрь 2023 года.
Валидация на 207 195 объявлениях за январь–февраль 2025 года.
Целевая переменная — цена объявления. Резерв A/B закрыт.</p>
<img alt="Сравнение ошибок и попаданий" src="data:image/png;base64,{image}">
{table(summary)}
<h2>Как менялась MAE по периодам, ₽</h2>{table(timeline)}
<p>Внутри PyCaret усреднены два окна проверки за май–июнь и июль–август.
Сентябрь оценён после обучения на январе–августе. Для валидации 2025 года
каждый кандидат заново обучен с включением сентября. Различаются периоды и объёмы обучения.
По этим цифрам нельзя установить причину изменения ошибки.</p>
<p>После загрузки максимальное расхождение прогнозов победителя
{info['max_reload_diff_rub']:.4f} ₽. Выбор на ранее использованной валидации.
Решение о выпуске модели пока не принято.</p></html>""", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    with threadpool_limits(limits=1):
        verify(parser.parse_args().run)

