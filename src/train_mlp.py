"""Первый эксперимент MLP. Запуск из корня проекта через python -m src.train_mlp."""
from datetime import date, datetime
import json
import logging
from time import perf_counter
import warnings

from matplotlib.figure import Figure
import numpy as np
import polars as pl

from src.features import MODEL
from src.mlp import build_mlp_model
from src.splits import ROOT, load_features
from src.temporal_analysis import calculate_temporal_metrics
from src.train_baseline import get_memory_usage, load_training_targets

EPOCHS = 20
LOG = logging.getLogger("autovalue.train_mlp")


def split_sample(keys, x, y):
    """Сортировать все поля вместе, затем оставить сентябрь для проверки."""
    y = np.asarray(y, dtype=float)
    if len(keys) != 5000 or len(x) != 5000 or y.shape != (5000,):
        raise ValueError("Ожидалось 5000 согласованных строк")
    if tuple(x.columns) != MODEL:
        raise ValueError("Неверный набор или порядок признаков")
    if keys["id"].null_count() or keys["id"].n_unique() != len(keys):
        raise ValueError("Пропущенный или повторный ID")
    dates = keys["date"]
    if dates.null_count() or not dates.is_between(date(2023, 1, 1), date(2023, 9, 30)).all():
        raise ValueError("Даты вне января–сентября 2023 года")
    if not np.isfinite(y).all() or np.any(y <= 0):
        raise ValueError("Некорректные цены")
    rows = keys.select("id", "date").hstack(x).with_columns(
        pl.Series("price", y)
    ).sort("date", "id")
    boundary = (rows["date"] < date(2023, 9, 1)).sum()
    if boundary != 4485:
        raise ValueError("Ожидалось 4485 строк до сентября и 515 в сентябре")

    def unpack(frame):
        return frame.select(*MODEL), frame["price"].to_numpy()

    return unpack(rows.head(boundary)), unpack(rows.slice(boundary))


def score(actual, pred):
    metrics = calculate_temporal_metrics(actual, pred)
    metrics["NonPositiveCount"] = int(np.count_nonzero(np.asarray(pred) <= 0))
    return metrics


def save_curve(loss, path):
    values = np.asarray(loss, dtype=float)
    if values.shape != (EPOCHS,) or not np.isfinite(values).all():
        raise ValueError("Ожидалось 20 конечных значений функции потерь")
    figure = Figure(figsize=(10, 5), layout="constrained")
    ax = figure.subplots()
    epochs = np.arange(1, EPOCHS + 1)
    ax.plot(epochs, values, color="#176c86", marker="o")
    ax.set(xticks=epochs, xlabel="Эпоха", ylabel="Значение функции потерь",
           title="AutoValue AI · Обучение MLP за январь–август 2023 года\n"
                 "Целевая переменная — стандартизованный логарифм цены")
    ax.grid(alpha=.2)
    figure.savefig(path, dpi=160)


def run(folder):
    keys, x = load_features("train_initial", 5000)
    train, check = split_sample(keys, x, load_training_targets(keys))
    LOG.info("Обучение за январь–август: %d, проверка за сентябрь: %d",
             len(train[0]), len(check[0]))
    model = build_mlp_model(epochs=EPOCHS)
    before, _ = get_memory_usage()
    LOG.info("Начало обучения MLP на CPU, %d эпох", EPOCHS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = perf_counter()
        model.fit(*train)
        elapsed = perf_counter() - start
    after, peak = get_memory_usage()
    messages = [f"{w.category.__name__}: {w.message}" for w in caught]
    for message in messages:
        LOG.warning(message)
    net = model.regressor_["regressor"]
    if net.n_iter_ != EPOCHS:
        raise ValueError(f"Выполнено {net.n_iter_} эпох вместо {EPOCHS}")
    save_curve(net.loss_curve_, folder / "loss.png")
    LOG.info("Время fit %.3f с. Память до/после %.1f / %.1f МиБ. Пик процесса %.1f МиБ",
             elapsed, before, after, peak)
    for epoch, loss in enumerate(net.loss_curve_, start=1):
        LOG.info("Эпоха %02d, loss %.8f", epoch, loss)
    result = {
        "sample": "train_initial_5000", "epochs": net.n_iter_,
        "input_width": int(net.coefs_[0].shape[0]), "seed": net.random_state,
        "fit_seconds": elapsed, "memory_mib": {"before": before, "after": after, "peak": peak},
        "warnings": messages, "loss": list(map(float, net.loss_curve_)),
    }
    sep_pred = model.predict(check[0])
    for name, actual, pred in [
        ("train_jan_aug", train[1], model.predict(train[0])),
        ("september", check[1], sep_pred),
    ]:
        m = score(actual, pred)
        result[name] = m
        LOG.info("%s | MAE %.0f ₽ | RMSE %.0f ₽ | R² %s | MedAPE %.2f%% | "
                 "±15%% %.2f%% | Bias %+.0f ₽ | прогнозов ≤ 0: %d",
                 name, m["MAE"], m["RMSE"], m["R2"], m["MedAPE"], m["HitRate_15"],
                 m["Bias"], m["NonPositiveCount"])
    result["positive_predictions"] = all(
        result[name]["NonPositiveCount"] == 0 for name in ("train_jan_aug", "september")
    )
    if not result["positive_predictions"]:
        LOG.warning("Есть неположительные прогнозы. Модель исключается из отбора.")
    table = check[0].select("brand", "model", "vehicle_age", "km").with_columns(
        pl.Series("actual_price", check[1]), pl.Series("predicted_price", sep_pred),
        pl.Series("error", sep_pred - check[1]),
    )
    table.write_parquet(folder / "september.parquet")
    for row in table.head(5).iter_rows(named=True):
        LOG.info("%s %s | объявление %.0f ₽ | прогноз %.0f ₽ | отклонение %+.0f ₽",
                 row["brand"], row["model"], row["actual_price"],
                 row["predicted_price"], row["error"])
    (folder / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = ROOT / "docs/reports/mlp_first" / stamp
    folder.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(folder / "run.log", encoding="utf8")
    ])
    LOG.info("Каталог запуска: %s", folder)
    try:
        run(folder)
    except Exception:
        LOG.exception("Запуск прерван")
        raise SystemExit(1)
    LOG.info("Готово. Результаты: %s", folder)


if __name__ == "__main__":
    main()

