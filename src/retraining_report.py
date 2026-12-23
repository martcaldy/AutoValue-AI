"""
AutoValue AI.

Сравнение результатов переобучения нейронной сети.
"""

import argparse
import json

import numpy as np
import pandas as pd

from matplotlib.figure import Figure

from pycaret.regression import RegressionExperiment

from threadpoolctl import threadpool_limits

from src.retraining import (
    ROOT,
    DIR,
    BASELINE_RUN,
    PROTOCOL,
    improvement,
    select_winner,
)

from src.run_retraining import (
    REPORT_ROOT,
    ARTIFACT_ROOT,
    MODEL_ROOT,
    load_baseline_info,
)

from src.persistence import validation, write_json

from src.pycaret_compare import forecast, eligible

from src.evaluate_mlp import add_cities

from src.train_mlp import score

from src.splits import sha


def header(text):

    print()
    print("=" * 90)
    print(text)
    print("=" * 90)


def load_baseline(keys, X, y):

    info, model_path = load_baseline_info()

    path = (

        ROOT

        / "artifacts"

        / "pycaret"

        / BASELINE_RUN

        / "predictions.parquet"

    )

    if sha(path) != info["predictions_sha256"]:

        raise ValueError(
            "Изменились прогнозы модели A"
        )

    data = pd.read_parquet(path)

    if not np.array_equal(
        data["id"].to_numpy(),
        keys["id"].to_numpy(),
    ):

        raise ValueError(
            "Нарушен порядок ID модели A"
        )

    if not np.array_equal(
        data["actual"].to_numpy(),
        y,
    ):

        raise ValueError(
            "Изменились фактические цены"
        )

    predictions = data["MLP_F"].to_numpy()

    experiment = RegressionExperiment()

    loaded = experiment.load_model(

        str(model_path.with_suffix("")),

        verbose=False,

    )

    repeated = forecast(

        experiment,

        loaded,

        X,

    )

    if not eligible(repeated, len(y)):

        raise ValueError(
            "Некорректные прогнозы модели A"
        )

    difference = np.max(
        np.abs(repeated - predictions)
    )

    if difference > 0.01:

        raise ValueError(
            "Модель A не воспроизводится"
        )

    print(
        f"Модель A успешно проверена. "
        f"Расхождение: {difference:.8f} ₽"
    )

    return predictions


def load_candidate(name, run_id, keys, y):

    folder = REPORT_ROOT / run_id / name

    info = json.loads(

        (folder / "metrics.json").read_text(
            encoding="utf-8"
        )

    )

    if (

        info["run_id"] != run_id

        or info["name"] != name

        or info["protocol"] != PROTOCOL

        or info["baseline_run"] != BASELINE_RUN

        or info["manifest_sha256"]
        != sha(DIR / "data_manifest.json")

        or info["lock_sha256"]
        != sha(ROOT / "requirements-pycaret.lock")

    ):

        raise ValueError(
            f"Несовместимые результаты {name}"
        )

    path = (

        ARTIFACT_ROOT

        / run_id

        / name

        / "validation_predictions.parquet"

    )

    model_path = (

        MODEL_ROOT

        / run_id

        / name

        / "model.pkl"

    )

    if sha(path) != info["predictions_sha256"]:

        raise ValueError(
            f"Изменены прогнозы {name}"
        )

    if sha(model_path) != info["model_sha256"]:

        raise ValueError(
            f"Изменена модель {name}"
        )

    data = pd.read_parquet(path)

    if not np.array_equal(

        data["id"].to_numpy(),

        keys["id"].to_numpy(),

    ):

        raise ValueError(
            f"Нарушен порядок ID {name}"
        )

    if not np.array_equal(

        data["actual_price"].to_numpy(),

        y,

    ):

        raise ValueError(
            f"Изменились цены {name}"
        )

    predictions = data[
        "predicted_price"
    ].to_numpy()

    if not eligible(predictions, len(y)):

        raise ValueError(
            f"Некорректные прогнозы {name}"
        )

    computed = score(y, predictions)

    for field, value in info["validation"].items():

        if not np.isclose(
            computed[field],
            value,
            rtol=1e-9,
        ):

            raise ValueError(
                f"Расхождение метрики {name}: {field}"
            )

    return predictions, info


def build_dashboard(
    table,
    ekb,
    folder,
):

    fig = Figure(
        figsize=(17, 12),
        layout="constrained",
    )

    axes = fig.subplots(3, 3)

    plots = [

        (
            table,
            "MAE",
            "Средняя абсолютная ошибка, ₽",
        ),

        (
            table,
            "RMSE",
            "RMSE, ₽",
        ),

        (
            table,
            "R2",
            "Коэффициент R²",
        ),

        (
            table,
            "MedAPE",
            "Медианная ошибка, %",
        ),

        (
            table,
            "HitRate_15",
            "Попадание в ±15%, %",
        ),

        (
            table,
            "Bias",
            "Систематическое смещение, ₽",
        ),

        (
            table,
            "UnderpredictionRate",
            "Заниженные прогнозы, %",
        ),

        (
            ekb,
            "MAE",
            "Екатеринбург · MAE, ₽",
        ),

        (
            ekb,
            "HitRate_15",
            "Екатеринбург · Попадание ±15%, %",
        ),

    ]

    colors = [

        "#607D8B",

        "#1976D2",

        "#00897B",

        "#E48728",

    ]

    for ax, item in zip(
        axes.flat,
        plots,
    ):

        data, field, title = item

        bars = ax.bar(

            data.index,

            data[field],

            color=colors,

            width=0.65,

        )

        values = data[field]

        if field == "R2":

            labels = [
                f"{value:.3f}"
                for value in values
            ]

        elif field in [
            "MAE",
            "RMSE",
            "Bias",
        ]:

            labels = [
                f"{value:,.0f}"
                for value in values
            ]

        else:

            labels = [
                f"{value:.2f}%"
                for value in values
            ]

        ax.bar_label(
            bars,
            labels=labels,
            padding=4,
            fontsize=9,
        )

        ax.margins(y=0.20)

        ax.axhline(
            0,
            color="#777777",
            linewidth=0.7,
        )

        ax.set_title(
            title,
            fontsize=12,
        )

        ax.grid(
            axis="y",
            alpha=0.2,
        )

    fig.suptitle(

        "AutoValue AI — эффективность переобучения",

        fontsize=19,

    )

    fig.savefig(
        folder / "01_dashboard.png",
        dpi=160,
    )


def plot_loss(infos, folder):

    fig = Figure(
        figsize=(12, 7),
        layout="constrained",
    )

    ax = fig.subplots()

    for name, info in infos.items():

        loss = info["loss_curve"]

        ax.plot(

            range(1, len(loss) + 1),

            loss,

            marker="o",

            markersize=4,

            label=name,

        )

    ax.set_xlabel("Эпоха")

    ax.set_ylabel(
        "Loss стандартизованного логарифма цены"
    )

    ax.set_title(
        "Изменение функции потерь при переобучении"
    )

    ax.grid(alpha=0.25)

    ax.legend()

    fig.savefig(
        folder / "02_loss.png",
        dpi=160,
    )


def plot_errors(y, predictions, folder):

    fig = Figure(
        figsize=(12, 7),
        layout="constrained",
    )

    ax = fig.subplots()

    for name, pred in predictions.items():

        errors = (

            pred - y

        ) / y * 100

        # График ограничен для удобства просмотра.
        # Метрики вычисляются на всех наблюдениях.

        ax.hist(

            errors,

            bins=160,

            range=(-100, 150),

            histtype="step",

            linewidth=1.7,

            label=name,

            weights=np.ones(len(errors))
            / len(errors) * 100,

        )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        label="Точный прогноз",
    )

    ax.set_xlabel(
        "Относительная ошибка прогноза, %"
    )

    ax.set_ylabel(
        "Доля всех объявлений в интервале, %"
    )

    ax.set_title(
        "Распределение ошибок прогнозирования"
    )

    ax.grid(alpha=0.2)

    ax.legend()

    fig.savefig(
        folder / "03_errors.png",
        dpi=160,
    )


def run(run_id):

    if not run_id.isdigit():

        raise ValueError("Некорректный ID")

    folder = REPORT_ROOT / run_id

    header(
        "AUTOVALUE AI — СРАВНЕНИЕ ПЕРЕОБУЧЕННЫХ МОДЕЛЕЙ"
    )

    keys, X, y = validation()

    y = np.asarray(y).reshape(-1)

    X = X.to_pandas()

    if len(y) != 207195:

        raise ValueError(
            "Неверный размер проверки"
        )

    cities = add_cities(

        pd.DataFrame({
            "id": keys["id"].to_numpy(),
        }),

        keys,

    )

    if not np.array_equal(
        cities["id"].to_numpy(),
        keys["id"].to_numpy(),
    ):

        raise ValueError(
            "Нарушен порядок городов"
        )

    mask = (

        cities["city"]

        == "Екатеринбург"

    ).to_numpy()

    if mask.sum() != 6094:

        raise ValueError(
            "Изменился размер Екатеринбурга"
        )

    predictions = {}

    infos = {}

    print("\nПроверяем исходную модель A...")

    predictions["A"] = load_baseline(
        keys,
        X,
        y,
    )

    for name in ["B1", "B2", "B3"]:

        print(f"Проверяем {name}...")

        pred, info = load_candidate(
            name,
            run_id,
            keys,
            y,
        )

        predictions[name] = pred

        infos[name] = info

    metrics = {}

    ekb_metrics = {}

    for name, pred in predictions.items():

        metrics[name] = score(
            y,
            pred,
        )

        ekb_metrics[name] = score(
            y[mask],
            pred[mask],
        )

    table = pd.DataFrame(metrics).T

    ekb = pd.DataFrame(ekb_metrics).T

    table["Improvement_percent"] = [

        improvement(

            table.loc["A", "MAE"],

            value,

        )

        for value in table["MAE"]

    ]

    header("РОССИЯ — 207 195 АВТОМОБИЛЕЙ")

    print(

        table[

            [
                "MAE",
                "RMSE",
                "R2",
                "MedAPE",
                "HitRate_15",
            ]

        ].round(3).to_string()

    )

    header("СИСТЕМАТИЧЕСКИЕ ОШИБКИ")

    print(

        table[

            [
                "Bias",
                "UnderpredictionRate",
                "NonPositiveCount",
                "Improvement_percent",
            ]

        ].round(3).to_string()

    )

    header("ЕКАТЕРИНБУРГ — 6 094 АВТОМОБИЛЯ")

    print(

        ekb[

            [
                "MAE",
                "RMSE",
                "R2",
                "MedAPE",
                "HitRate_15",
                "Bias",
            ]

        ].round(3).to_string()

    )

    header("ВЫЧИСЛИТЕЛЬНЫЕ ЗАТРАТЫ")

    resources = pd.DataFrame({

        name: {

            "Inputs": info["input_width"],

            "Parameters": info["parameters_count"],

            "Fit_seconds": info["training_seconds"],

            "Prediction_seconds":
                info["prediction_seconds"],

            "Peak_memory_MiB":
                info["peak_memory_mib"],

        }

        for name, info in infos.items()

    }).T

    print(
        resources.round(2).to_string()
    )

    winner = select_winner(metrics)

    ekb_winner = select_winner(ekb_metrics)

    header("РЕЗУЛЬТАТ ИССЛЕДОВАНИЯ")

    print(f"Лучшая модель России: {winner}")

    print(
        f"Лучшая модель Екатеринбурга: "
        f"{ekb_winner}"
    )

    print(
        f"Исходная MAE: "
        f"{metrics['A']['MAE']:,.0f} ₽"
    )

    print(
        f"Лучшая MAE: "
        f"{metrics[winner]['MAE']:,.0f} ₽"
    )

    print(
        f"Улучшение: "
        f"{table.loc[winner, 'Improvement_percent']:.2f}%"
    )

    print(
        f"Попадание ±15% исходной модели: "
        f"{metrics['A']['HitRate_15']:.2f}%"
    )

    print(
        f"Попадание ±15% лучшей модели: "
        f"{metrics[winner]['HitRate_15']:.2f}%"
    )

    table.to_csv(
        folder / "comparison.csv",
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        index_label="Model",
    )

    ekb.to_csv(
        folder / "ekaterinburg.csv",
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        index_label="Model",
    )

    resources.to_csv(
        folder / "resources.csv",
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        index_label="Model",
    )

    print("\nПостроение графиков...")

    build_dashboard(
        table,
        ekb,
        folder,
    )

    plot_loss(
        infos,
        folder,
    )

    plot_errors(
        y,
        predictions,
        folder,
    )

    summary = {

        "run_id": run_id,

        "protocol": PROTOCOL,

        "baseline_run": BASELINE_RUN,

        "winner": winner,

        "ekaterinburg_winner": ekb_winner,

        "validation": metrics,

        "ekaterinburg": ekb_metrics,

        "improvement_percent": float(

            table.loc[
                winner,
                "Improvement_percent",
            ]

        ),

    }

    write_json(
        folder / "summary.json",
        summary,
    )

    header("ОТЧЁТ СФОРМИРОВАН")

    print(f"Результаты: {folder}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    with threadpool_limits(limits=1):

        run(args.run_id)


if __name__ == "__main__":

    main()