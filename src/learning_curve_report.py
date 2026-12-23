"""
AutoValue AI.

Итоговый отчёт по кривым обучения.
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from src.learning_curve_data import (
    ROOT,
    SIZES,
)

from src.splits import sha


# ============================================================
# 1. Загрузка результатов
# ============================================================

def load_results(run_id):

    if not run_id.isdigit():

        raise ValueError(
            "Некорректный идентификатор"
        )

    folder = (

        ROOT

        / "docs"

        / "reports"

        / "learning_curve"

        / run_id

    )

    rows = []

    histories = {}

    reference_ids = None

    reference_prices = None

    for size in SIZES:

        path = (
            folder
            / str(size)
            / "metrics.json"
        )

        if not path.exists():

            print(
                f"Выборка {size:,} ещё не завершена"
            )

            continue

        data = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

        if (
            data["training_rows"] != size
            or data["run_id"] != run_id
        ):

            raise ValueError(
                "Смешаны результаты экспериментов"
            )

        prediction_path = (

            ROOT

            / "artifacts"

            / "learning_curve"

            / run_id

            / str(size)

            / "validation_predictions.parquet"

        )

        if (
            sha(prediction_path)
            != data["predictions_sha256"]
        ):

            raise ValueError(
                "Изменились сохранённые прогнозы"
            )

        predictions = pd.read_parquet(

            prediction_path,

            columns=["id", "actual_price"]

        ).sort_values("id")

        if (
            predictions["id"].duplicated().any()
            or len(predictions) != 207195
        ):

            raise ValueError(
                "Ошибка валидационных ID"
            )

        ids = predictions["id"].to_numpy()

        prices = predictions["actual_price"].to_numpy()

        if reference_ids is None:

            reference_ids = ids

            reference_prices = prices

        else:

            np.testing.assert_array_equal(
                ids,
                reference_ids
            )

            np.testing.assert_array_equal(
                prices,
                reference_prices
            )

        train = data["train"]

        validation = data["validation"]

        ekb = data["ekaterinburg"]

        history = pd.DataFrame(
            data["internal_history"]
        )

        histories[size] = history

        valid_epochs = history[
            history["NonPositiveCount"] == 0
        ]

        best_epoch = (

            int(
                valid_epochs.loc[
                    valid_epochs["MAE"].idxmin(),
                    "epoch"
                ]
            )

            if not valid_epochs.empty

            else None

        )

        rows.append({

            "Size": size,

            "Inputs": data["input_width"],

            "Parameters": data["parameters_count"],

            "Updates": data["weight_updates"],

            "Train_MAE": train["MAE"],

            "Validation_MAE": validation["MAE"],

            "RMSE": validation["RMSE"],

            "R2": validation["R2"],

            "MedAPE": validation["MedAPE"],

            "Train_Hit15": train["HitRate_15"],

            "Hit15": validation["HitRate_15"],

            "Bias": validation["Bias"],

            "Underprediction": (
                validation["UnderpredictionRate"]
            ),

            "MAE_Gap": data["mae_gap"],

            "Hit_Gap": data["hit_gap"],

            "EKB_MAE": ekb["MAE"],

            "EKB_Hit15": ekb["HitRate_15"],

            "Fit_seconds": data["training_seconds"],

            "Predict_seconds": (
                data["prediction_seconds"]
            ),

            "Peak_memory_MiB": (
                data["peak_memory_mib"]
            ),

            "Best_internal_epoch": best_epoch,

            "Eligible": data["positive_predictions"],

        })

    if not rows:

        raise ValueError(
            "Завершённые эксперименты отсутствуют"
        )

    return (
        folder,
        pd.DataFrame(rows),
        histories
    )


# ============================================================
# 2. Построение графиков
# ============================================================

def build_dashboard(folder, data):

    figures = folder / "figures"

    figures.mkdir(
        parents=True,
        exist_ok=True
    )

    labels = [

        f"{size // 1000}K"

        for size in data["Size"]

    ]

    x = np.arange(len(labels))

    charts = [

        (
            "Train_MAE",
            "Validation_MAE",
            "Средняя абсолютная ошибка",
            "Тысячи рублей",
            1000
        ),

        (
            "R2",
            None,
            "Коэффициент детерминации R²",
            "R²",
            1
        ),

        (
            "Train_Hit15",
            "Hit15",
            "Попадание в диапазон ±15%",
            "Проценты",
            1
        ),

        (
            "MAE_Gap",
            None,
            "Разрыв MAE между выборками",
            "Тысячи рублей",
            1000
        ),

        (
            "Bias",
            None,
            "Систематическое смещение",
            "Тысячи рублей",
            1000
        ),

        (
            "Fit_seconds",
            None,
            "Время обучения",
            "Секунды",
            1
        ),

        (
            "Peak_memory_MiB",
            None,
            "Пиковая память процесса",
            "МиБ",
            1
        ),

        (
            "EKB_MAE",
            None,
            "Екатеринбург — MAE",
            "Тысячи рублей",
            1000
        ),

        (
            "EKB_Hit15",
            None,
            "Екатеринбург — попадание ±15%",
            "Проценты",
            1
        ),

    ]

    def draw(ax, chart):

        first, second, title, ylabel, scale = chart

        values = (
            data[first].to_numpy()
            / scale
        )

        ax.plot(

            x,

            values,

            color="#2563EB",

            marker="o",

            linewidth=2.5,

            label=(
                "Обучение"
                if second
                else first
            ),

        )

        if second:

            second_values = (
                data[second].to_numpy()
                / scale
            )

            ax.plot(

                x,

                second_values,

                color="#EA580C",

                marker="o",

                linewidth=2.5,

                label="Валидация",

            )

            ax.legend()

        else:

            for index, value in enumerate(values):

                ax.annotate(

                    f"{value:.3f}",

                    (index, value),

                    textcoords="offset points",

                    xytext=(0, 8),

                    ha="center",

                    fontsize=8

                )

        if first == "Bias":

            ax.axhline(
                0,
                color="black",
                linestyle="--",
                linewidth=1
            )

        ax.set_title(
            title,
            fontsize=12
        )

        ax.set_xticks(x)

        ax.set_xticklabels(labels)

        ax.set_xlabel(
            "Размер обучающей выборки"
        )

        ax.set_ylabel(ylabel)

        ax.margins(
            x=0.12,
            y=0.2
        )

        ax.grid(alpha=0.25)

    dashboard, axes = plt.subplots(
        3,
        3,
        figsize=(19, 15)
    )

    dashboard.suptitle(
        "AutoValue AI — влияние объёма обучения",
        fontsize=19,
        fontweight="bold"
    )

    for index, chart in enumerate(charts):

        draw(
            axes.flat[index],
            chart
        )

        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        draw(ax, chart)

        fig.tight_layout()

        fig.savefig(

            figures
            / f"{index + 1:02d}_{chart[0]}.png",

            dpi=180,

            bbox_inches="tight",

        )

        plt.close(fig)

    dashboard.tight_layout(
        rect=(0, 0, 1, 0.96)
    )

    dashboard.savefig(

        figures / "10_dashboard.png",

        dpi=160,

        bbox_inches="tight",

    )

    plt.close(dashboard)


# ============================================================
# 3. Графики внутренней проверки
# ============================================================

def build_epoch_figures(folder, histories):

    figures = folder / "figures"

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(14, 10)
    )

    for size, history in histories.items():

        label = f"{size // 1000}K"

        axes[0].plot(

            history["epoch"],

            history["MAE"] / 1000,

            marker="o",

            markersize=3,

            label=label

        )

        axes[1].plot(

            history["epoch"],

            history["HitRate_15"],

            marker="o",

            markersize=3,

            label=label

        )

    axes[0].set_title(
        "Внутренняя проверка — MAE на сентябре 2023"
    )

    axes[0].set_ylabel("Тысячи рублей")

    axes[1].set_title(
        "Внутренняя проверка — попадание ±15%"
    )

    axes[1].set_ylabel("Проценты")

    for ax in axes:

        ax.set_xlabel("Эпоха")

        ax.legend()

        ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        figures / "11_internal_epochs.png",

        dpi=180,

        bbox_inches="tight",

    )

    plt.close(fig)


# ============================================================
# 4. Формирование итогового отчёта
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        type=str,
        required=True
    )

    args = parser.parse_args()

    folder, data, histories = load_results(
        args.run_id
    )

    print("=" * 75)

    print("AUTOVALUE AI — LEARNING CURVES")

    print("=" * 75)

    print(
        f"Завершено экспериментов: "
        f"{len(data)} из {len(SIZES)}"
    )

    data.to_csv(

        folder / "comparison.csv",

        index=False,

        encoding="utf-8-sig",

        sep=";",

        decimal=","

    )

    columns = [

        "Size",

        "Validation_MAE",

        "RMSE",

        "R2",

        "MedAPE",

        "Hit15",

        "Bias",

    ]

    print("\nОСНОВНЫЕ МЕТРИКИ")

    print(

        data[columns]

        .round(3)

        .to_string(index=False)

    )

    print("\nКАЧЕСТВО ОБУЧЕНИЯ И ВАЛИДАЦИИ")

    print(

        data[
            [
                "Size",
                "Train_MAE",
                "Validation_MAE",
                "MAE_Gap",
                "Train_Hit15",
                "Hit15",
            ]
        ]

        .round(2)

        .to_string(index=False)

    )

    print("\nЕКАТЕРИНБУРГ")

    print(

        data[
            [
                "Size",
                "EKB_MAE",
                "EKB_Hit15",
            ]
        ]

        .round(2)

        .to_string(index=False)

    )

    print("\nВЫЧИСЛИТЕЛЬНЫЕ ЗАТРАТЫ")

    print(

        data[
            [
                "Size",
                "Inputs",
                "Parameters",
                "Updates",
                "Fit_seconds",
                "Peak_memory_MiB",
            ]
        ]

        .round(2)

        .to_string(index=False)

    )

    print("\nВНУТРЕННЯЯ ПРОВЕРКА")

    print(

        data[
            [
                "Size",
                "Best_internal_epoch",
            ]
        ]

        .to_string(index=False)

    )

    eligible = data[
        data["Eligible"]
    ]

    if not eligible.empty:

        best = eligible.loc[
            eligible["Validation_MAE"].idxmin()
        ]

        print("\nЛУЧШАЯ МОДЕЛЬ ПО MAE")

        print(
            f"Размер обучения: "
            f"{int(best['Size']):,}"
        )

        print(
            f"MAE: "
            f"{best['Validation_MAE']:,.0f} ₽"
        )

        print(
            f"HitRate ±15%: "
            f"{best['Hit15']:.2f}%"
        )

    else:

        print(
            "Нет моделей с полностью "
            "положительными прогнозами."
        )

    build_dashboard(
        folder,
        data
    )

    build_epoch_figures(
        folder,
        histories
    )

    print("\nОтчёт сформирован.")

    print(f"Каталог: {folder}")


if __name__ == "__main__":

    main()