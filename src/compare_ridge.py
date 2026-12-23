"""
Сравнение Ridge Regression и Ridge Log Regression.

Проект AutoValue AI.
Задача 8.1.5.

Запуск:

python -m src.compare_ridge
"""

import json

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from src.baseline import build_ridge_model

from src.splits import load_features

from src.train_baseline import (
    load_training_targets,
    get_memory_usage,
)

from src.evaluate_baseline import (
    calculate_metrics,
    load_validation_targets,
    print_metrics,
    predict_in_batches,
    create_results_table,
    group_metrics,
)


# ============================================================
# 1. НАСТРОЙКИ
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BASELINE_DIR = (
    ROOT / "docs" / "reports" / "baseline"
)

BASELINE_ARTIFACTS = (
    ROOT / "artifacts" / "baseline"
)

LOG_REPORT_DIR = (
    ROOT / "docs" / "reports" / "ridge_log"
)

LOG_ARTIFACTS = (
    ROOT / "artifacts" / "ridge_log"
)

COMPARISON_DIR = (
    ROOT / "docs" / "reports" / "ridge_comparison"
)

FIGURES_DIR = COMPARISON_DIR / "figures"

TRAIN_SIZE = 5000

VALIDATION_SIZE = 207195

RANDOM_STATE = 42


# ============================================================
# 2. СРЕДНЕЕ ЗНАКОВОЕ ОТКЛОНЕНИЕ
# ============================================================

def calculate_bias(actual, predicted):
    """
    Среднее отклонение прогноза от цены объявления.

    Положительное значение — модель в среднем завышает цену.
    Отрицательное значение — модель в среднем занижает цену.
    """

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(predicted, dtype=float)

    if actual.shape != predicted.shape:
        raise ValueError(
            "Размерности массивов не совпадают"
        )

    if actual.size == 0:
        raise ValueError(
            "Получены пустые массивы"
        )

    if not (
        np.isfinite(actual).all()
        and np.isfinite(predicted).all()
    ):
        raise ValueError(
            "Обнаружены некорректные значения"
        )

    return float(
        np.mean(predicted - actual)
    )


# ============================================================
# 3. ПРОВЕРКА СОВПАДЕНИЯ АВТОМОБИЛЕЙ
# ============================================================

def verify_same_cars(first, second):
    """
    Проверяем одинаковые ID, порядок и цены.
    """

    if len(first) != len(second):
        raise ValueError(
            "Различается количество автомобилей"
        )

    if (
        first["id"].isna().any()
        or second["id"].isna().any()
    ):
        raise ValueError(
            "Обнаружены пустые ID"
        )

    if (
        first["id"].duplicated().any()
        or second["id"].duplicated().any()
    ):
        raise ValueError(
            "Обнаружены повторяющиеся ID"
        )

    if not np.array_equal(
        first["id"].to_numpy(),
        second["id"].to_numpy()
    ):
        raise ValueError(
            "Различаются ID или порядок автомобилей"
        )

    if not np.array_equal(
        first["actual_price"].to_numpy(),
        second["actual_price"].to_numpy()
    ):
        raise ValueError(
            "Различаются цены автомобилей"
        )


# ============================================================
# 4. СРАВНЕНИЕ МЕТРИК
# ============================================================

def compare_metrics(baseline, logarithmic):
    """
    Разница рассчитывается как Ridge Log минус Ridge.
    """

    if set(baseline) != set(logarithmic):
        raise ValueError(
            "Перечни метрик не совпадают"
        )

    records = []

    for metric in baseline:

        old_value = baseline[metric]

        new_value = logarithmic[metric]

        if old_value is None or new_value is None:
            difference = None
        else:
            difference = new_value - old_value

        records.append({
            "metric": metric,
            "Ridge": old_value,
            "Ridge_Log": new_value,
            "difference": difference,
        })

    return pd.DataFrame(records)


# ============================================================
# 5. СОХРАНЕНИЕ ГРАФИКОВ
# ============================================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 6. СРАВНИТЕЛЬНЫЕ ГРАФИКИ
# ============================================================

def build_comparison_figures(
    baseline_results,
    log_results,
    baseline_metrics,
    log_metrics
):

    sns.set_theme(
        style="whitegrid",
        font="DejaVu Sans"
    )

    colors = ["#4472C4", "#21966E"]

    # --------------------------------------------------------
    # График 1. MAE и RMSE
    # --------------------------------------------------------

    labels = ["MAE", "RMSE"]

    ridge_values = [
        baseline_metrics["MAE"] / 1000,
        baseline_metrics["RMSE"] / 1000,
    ]

    log_values = [
        log_metrics["MAE"] / 1000,
        log_metrics["RMSE"] / 1000,
    ]

    x = np.arange(len(labels))

    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(
        x - width / 2,
        ridge_values,
        width,
        label="Ridge",
        color=colors[0]
    )

    bars2 = ax.bar(
        x + width / 2,
        log_values,
        width,
        label="Ridge Log",
        color=colors[1]
    )

    ax.bar_label(bars1, fmt="%.0f", padding=3)

    ax.bar_label(bars2, fmt="%.0f", padding=3)

    ax.set_xticks(x, labels)

    ax.set_ylabel("Ошибка, тыс. ₽")

    ax.set_title("Сравнение абсолютных ошибок моделей")

    ax.set_ylim(
        0,
        max(ridge_values + log_values) * 1.2
    )

    ax.legend()

    save_figure("01_mae_rmse_comparison.png")


    # --------------------------------------------------------
    # График 2. Hit Rate
    # --------------------------------------------------------

    labels = ["±10%", "±15%", "±20%"]

    ridge_values = [
        baseline_metrics["HitRate_10"],
        baseline_metrics["HitRate_15"],
        baseline_metrics["HitRate_20"],
    ]

    log_values = [
        log_metrics["HitRate_10"],
        log_metrics["HitRate_15"],
        log_metrics["HitRate_20"],
    ]

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(
        x - width / 2,
        ridge_values,
        width,
        label="Ridge",
        color=colors[0]
    )

    bars2 = ax.bar(
        x + width / 2,
        log_values,
        width,
        label="Ridge Log",
        color=colors[1]
    )

    ax.bar_label(
        bars1,
        fmt="%.1f%%",
        padding=3
    )

    ax.bar_label(
        bars2,
        fmt="%.1f%%",
        padding=3
    )

    ax.set_xticks(x, labels)

    ax.set_ylim(0, 105)

    ax.set_ylabel("Доля прогнозов, %")

    ax.set_title("Попадание в допустимый диапазон цены")

    ax.legend()

    save_figure("02_hit_rate_comparison.png")


    # --------------------------------------------------------
    # График 3. Неположительные прогнозы
    # --------------------------------------------------------

    values = [
        baseline_metrics["NonPositiveRate"],
        log_metrics["NonPositiveRate"],
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        ["Ridge", "Ridge Log"],
        values,
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

    ax.set_ylabel("Доля прогнозов, %")

    ax.set_title("Неположительные прогнозы стоимости")

    ax.set_ylim(0, max(values + [1]) * 1.25)

    save_figure("03_non_positive_comparison.png")


    # --------------------------------------------------------
    # График 4. Ошибка в зависимости от возраста
    # --------------------------------------------------------

    ridge_age = (
        baseline_results
        .groupby("vehicle_age")["percentage_error"]
        .median()
    )

    log_age = (
        log_results
        .groupby("vehicle_age")["percentage_error"]
        .median()
    )

    plt.figure(figsize=(11, 6))

    plt.plot(
        ridge_age.index,
        ridge_age.values,
        label="Ridge",
        color=colors[0],
        marker="o",
        markersize=4
    )

    plt.plot(
        log_age.index,
        log_age.values,
        label="Ridge Log",
        color=colors[1],
        marker="o",
        markersize=4
    )

    plt.xlabel("Возраст автомобиля, лет")

    plt.ylabel("Медианная процентная ошибка, %")

    plt.title("Влияние возраста автомобиля на ошибку")

    plt.legend()

    save_figure("04_age_comparison.png")


    # --------------------------------------------------------
    # График 5. Автомобили стоимостью до 3 млн рублей
    # --------------------------------------------------------

    selected = baseline_results[
        baseline_results["actual_price"] <= 3000000
    ]

    sample = selected.sample(
        n=min(len(selected), 10000),
        random_state=RANDOM_STATE
    )

    indices = sample.index

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 7),
        sharex=True,
        sharey=True
    )

    datasets = [
        baseline_results,
        log_results
    ]

    titles = [
        "Ridge",
        "Ridge Log"
    ]

    for ax, dataset, title, color in zip(
        axes,
        datasets,
        titles,
        colors
    ):

        points = dataset.loc[indices]

        ax.scatter(
            points["actual_price"] / 1000000,
            points["predicted_price"] / 1000000,
            alpha=0.2,
            s=9,
            color=color
        )

        ax.plot(
            [0, 3],
            [0, 3],
            color="red",
            linestyle="--",
            label="Идеальный прогноз"
        )

        ax.set_title(title)

        ax.set_xlabel("Цена объявления, млн ₽")

        ax.legend()

    axes[0].set_ylabel("Прогноз модели, млн ₽")

    fig.suptitle(
        "Сравнение прогнозов для автомобилей до 3 млн ₽"
    )

    save_figure("05_predictions_comparison.png")


    # --------------------------------------------------------
    # График 6. Ошибка по ценовым категориям
    # --------------------------------------------------------

    price_groups = pd.cut(
        baseline_results["actual_price"],
        bins=[
            0,
            300000,
            500000,
            1000000,
            1500000,
            2000000,
            3000000,
            5000000,
            np.inf
        ],
        labels=[
            "До 300 тыс.",
            "300–500 тыс.",
            "500 тыс. – 1 млн",
            "1–1,5 млн",
            "1,5–2 млн",
            "2–3 млн",
            "3–5 млн",
            "Более 5 млн"
        ]
    )

    price_table = pd.DataFrame({
        "price_group": price_groups,
        "Ridge": baseline_results["percentage_error"],
        "Ridge Log": log_results["percentage_error"],
    })

    grouped = (
        price_table
        .groupby("price_group", observed=True)
        [["Ridge", "Ridge Log"]]
        .median()
    )

    ax = grouped.plot(
        kind="bar",
        figsize=(13, 7),
        color=colors
    )

    ax.set_xlabel("Стоимость автомобиля")

    ax.set_ylabel("Медианная процентная ошибка, %")

    ax.set_title(
        "Сравнение ошибок по ценовым категориям"
    )

    plt.xticks(rotation=30, ha="right")

    save_figure("06_price_comparison.png")


    # --------------------------------------------------------
    # График 7. Неположительные прогнозы по возрасту
    # --------------------------------------------------------

    ridge_negative = (
        baseline_results
        .assign(
            negative=baseline_results["predicted_price"] <= 0
        )
        .groupby("vehicle_age")["negative"]
        .mean() * 100
    )

    log_negative = (
        log_results
        .assign(
            negative=log_results["predicted_price"] <= 0
        )
        .groupby("vehicle_age")["negative"]
        .mean() * 100
    )

    plt.figure(figsize=(11, 6))

    plt.plot(
        ridge_negative.index,
        ridge_negative.values,
        label="Ridge",
        color=colors[0],
        marker="o",
        markersize=4
    )

    plt.plot(
        log_negative.index,
        log_negative.values,
        label="Ridge Log",
        color=colors[1],
        marker="o",
        markersize=4
    )

    plt.xlabel("Возраст автомобиля, лет")

    plt.ylabel("Неположительные прогнозы, %")

    plt.title(
        "Неположительные прогнозы по возрасту автомобиля"
    )

    plt.legend()

    save_figure("07_negative_by_age.png")


    # --------------------------------------------------------
    # График 8. Логарифмический масштаб
    # --------------------------------------------------------

    selected = baseline_results[
        (baseline_results["predicted_price"] > 0)
        & (log_results["predicted_price"] > 0)
    ]

    if not selected.empty:

        sample = selected.sample(
            n=min(len(selected), 10000),
            random_state=RANDOM_STATE
        )

        indices = sample.index

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(15, 7),
            sharex=True,
            sharey=True
        )

        minimum = sample["actual_price"].min()

        maximum = sample["actual_price"].max()

        for ax, dataset, title, color in zip(
            axes,
            datasets,
            titles,
            colors
        ):

            points = dataset.loc[indices]

            ax.scatter(
                points["actual_price"],
                points["predicted_price"],
                alpha=0.2,
                s=9,
                color=color
            )

            ax.plot(
                [minimum, maximum],
                [minimum, maximum],
                color="red",
                linestyle="--"
            )

            ax.set_xscale("log")

            ax.set_yscale("log")

            ax.set_title(title)

            ax.set_xlabel("Цена объявления, ₽")

        axes[0].set_ylabel("Прогноз модели, ₽")

        excluded = len(baseline_results) - len(selected)

        fig.suptitle(
            "Логарифмический масштаб. "
            f"Исключено неположительных пар: {excluded}"
        )

        save_figure("08_log_scale_comparison.png")


# ============================================================
# 7. ОСНОВНАЯ ПРОГРАММА
# ============================================================

def main():

    total_start = perf_counter()

    for directory in [
        LOG_REPORT_DIR,
        LOG_ARTIFACTS,
        COMPARISON_DIR,
        FIGURES_DIR
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    print("=" * 70)

    print("AUTOVALUE AI")

    print("Сравнение Ridge и Ridge Log")

    print("=" * 70)


    # --------------------------------------------------------
    # 1. Загрузка предыдущих результатов
    # --------------------------------------------------------

    print("\n[1/8] Загрузка обычной Ridge...")

    baseline_results = pd.read_parquet(
        BASELINE_ARTIFACTS
        / "validation_predictions.parquet"
    ).reset_index(drop=True)

    with open(
        BASELINE_DIR / "metrics.json",
        encoding="utf-8"
    ) as file:

        previous_metrics = json.load(file)

    if (
        previous_metrics["model"] != "Ridge"
        or previous_metrics["log_target"] is not False
        or previous_metrics["alpha"] != 1.0
        or previous_metrics["train_size"] != TRAIN_SIZE
    ):
        raise ValueError(
            "Параметры базового эксперимента не совпадают"
        )

    print(
        f"Загружено прогнозов Ridge: "
        f"{len(baseline_results):,}"
    )


    # --------------------------------------------------------
    # 2. Подготовка обучающих данных
    # --------------------------------------------------------

    print("\n[2/8] Загрузка обучающих данных...")

    train_keys, X_train = load_features(
        "train_initial",
        TRAIN_SIZE
    )

    y_train = load_training_targets(train_keys)

    if len(X_train) != TRAIN_SIZE:

        raise ValueError(
            "Неверный размер обучающей выборки"
        )


    # --------------------------------------------------------
    # 3. Обучение Ridge Log
    # --------------------------------------------------------

    print("\n[3/8] Обучение Ridge Log...")

    model = build_ridge_model(
        alpha=1.0,
        log_target=True
    )

    train_start = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - train_start

    print(
        f"Время обучения: {training_time:.3f} сек."
    )


    # --------------------------------------------------------
    # 4. Загрузка валидационной выборки
    # --------------------------------------------------------

    print("\n[4/8] Загрузка валидации...")

    validation_keys, X_validation = load_features(
        "validation"
    )

    y_validation = load_validation_targets(
        validation_keys
    )

    if len(X_validation) != VALIDATION_SIZE:

        raise ValueError(
            "Неверный размер валидационной выборки"
        )

    if set(train_keys["id"].to_list()).intersection(
        validation_keys["id"].to_list()
    ):

        raise ValueError(
            "Выборки пересекаются"
        )


    # --------------------------------------------------------
    # 5. Получение прогнозов
    # --------------------------------------------------------

    print("\n[5/8] Прогнозирование Ridge Log...")

    predict_start = perf_counter()

    train_predictions = model.predict(X_train)

    validation_predictions = predict_in_batches(
        model,
        X_validation,
        batch_size=10000
    )

    prediction_time = perf_counter() - predict_start

    if not np.isfinite(validation_predictions).all():

        raise ValueError(
            "Некорректные прогнозы Ridge Log"
        )

    print(
        f"Время прогнозирования: "
        f"{prediction_time:.3f} сек."
    )

    print(
        f"Минимальный прогноз: "
        f"{validation_predictions.min():,.2f} ₽"
    )

    print(
        f"Максимальный прогноз: "
        f"{validation_predictions.max():,.2f} ₽"
    )


    # --------------------------------------------------------
    # 6. Расчёт метрик
    # --------------------------------------------------------

    print("\n[6/8] Расчёт показателей...")

    train_metrics = calculate_metrics(
        y_train,
        train_predictions
    )

    train_metrics["MBE"] = calculate_bias(
        y_train,
        train_predictions
    )

    log_metrics = calculate_metrics(
        y_validation,
        validation_predictions
    )

    log_metrics["MBE"] = calculate_bias(
        y_validation,
        validation_predictions
    )

    log_results = create_results_table(
        validation_keys,
        X_validation,
        y_validation,
        validation_predictions
    )

    verify_same_cars(
        baseline_results,
        log_results
    )

    print("ID и цены автомобилей совпадают.")

    log_results["city"] = (
        baseline_results["city"].to_numpy()
    )

    log_results["price_group"] = (
        baseline_results["price_group"].to_numpy()
    )

    baseline_metrics = calculate_metrics(
        baseline_results["actual_price"],
        baseline_results["predicted_price"]
    )

    for metric, value in previous_metrics["validation"].items():

        if not np.isclose(
            baseline_metrics[metric],
            value
        ):

            raise ValueError(
                f"Не совпадает базовая метрика {metric}"
            )

    baseline_metrics["MBE"] = calculate_bias(
        baseline_results["actual_price"],
        baseline_results["predicted_price"]
    )

    print_metrics(
        "RIDGE LOG — ОБУЧАЮЩАЯ ВЫБОРКА",
        train_metrics
    )

    print_metrics(
        "RIDGE LOG — ВАЛИДАЦИОННАЯ ВЫБОРКА",
        log_metrics
    )

    print(
        f"Среднее знаковое отклонение: "
        f"{log_metrics['MBE']:,.2f} ₽"
    )

    print(
        "Количество неположительных прогнозов: "
        f"{np.sum(validation_predictions <= 0):,}"
    )


    # --------------------------------------------------------
    # 7. Анализ по Екатеринбургу
    # --------------------------------------------------------

    print("\n[7/8] Сравнение моделей...")

    ekb_log = log_results[
        log_results["city"] == "Екатеринбург"
    ]

    ekb_baseline = baseline_results[
        baseline_results["city"] == "Екатеринбург"
    ]

    if ekb_log.empty:

        raise ValueError(
            "Отсутствуют автомобили Екатеринбурга"
        )

    ekb_log_metrics = calculate_metrics(
        ekb_log["actual_price"],
        ekb_log["predicted_price"]
    )

    ekb_log_metrics["MBE"] = calculate_bias(
        ekb_log["actual_price"],
        ekb_log["predicted_price"]
    )

    ekb_baseline_metrics = calculate_metrics(
        ekb_baseline["actual_price"],
        ekb_baseline["predicted_price"]
    )

    ekb_baseline_metrics["MBE"] = calculate_bias(
        ekb_baseline["actual_price"],
        ekb_baseline["predicted_price"]
    )

    print_metrics(
        f"RIDGE LOG — ЕКАТЕРИНБУРГ "
        f"({len(ekb_log):,} автомобилей)",
        ekb_log_metrics
    )

    comparison = compare_metrics(
        baseline_metrics,
        log_metrics
    )

    ekb_comparison = compare_metrics(
        ekb_baseline_metrics,
        ekb_log_metrics
    )

    print("\nСРАВНЕНИЕ НА ВАЛИДАЦИОННОЙ ВЫБОРКЕ")

    print(
        comparison.round(3).to_string(index=False)
    )

    print("\nСРАВНЕНИЕ В ЕКАТЕРИНБУРГЕ")

    print(
        ekb_comparison.round(3).to_string(index=False)
    )


    # --------------------------------------------------------
    # 8. Сохранение результатов
    # --------------------------------------------------------

    print("\n[8/8] Сохранение результатов и графиков...")

    comparison.to_csv(
        COMPARISON_DIR / "comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    ekb_comparison.to_csv(
        COMPARISON_DIR / "comparison_ekaterinburg.csv",
        index=False,
        encoding="utf-8-sig"
    )

    brand_results = group_metrics(
        log_results,
        "brand"
    )

    age_results = group_metrics(
        log_results,
        "vehicle_age"
    )

    price_results = group_metrics(
        log_results,
        "price_group"
    )

    brand_results.to_csv(
        LOG_REPORT_DIR / "metrics_by_brand.csv",
        index=False,
        encoding="utf-8-sig"
    )

    age_results.to_csv(
        LOG_REPORT_DIR / "metrics_by_age.csv",
        index=False,
        encoding="utf-8-sig"
    )

    price_results.to_csv(
        LOG_REPORT_DIR / "metrics_by_price.csv",
        index=False,
        encoding="utf-8-sig"
    )

    log_results.to_parquet(
        LOG_ARTIFACTS / "validation_predictions.parquet",
        index=False
    )

    summary = {
        "model": "Ridge Log",
        "alpha": 1.0,
        "log_target": True,
        "train_size": len(X_train),
        "validation_size": len(X_validation),
        "training_time_seconds": training_time,
        "prediction_time_seconds": prediction_time,
        "train": train_metrics,
        "validation": log_metrics,
        "ekaterinburg": ekb_log_metrics,
    }

    with open(
        LOG_REPORT_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )

    build_comparison_figures(
        baseline_results,
        log_results,
        baseline_metrics,
        log_metrics
    )

    # --------------------------------------------------------
    # Итог эксперимента
    # --------------------------------------------------------

    total_time = perf_counter() - total_start

    current_memory, peak_memory = get_memory_usage()

    print("\n" + "=" * 70)

    print("ЭКСПЕРИМЕНТ ЗАВЕРШЁН")

    print("=" * 70)

    mae_change = (
        baseline_metrics["MAE"]
        - log_metrics["MAE"]
    ) / baseline_metrics["MAE"] * 100

    medape_change = (
        baseline_metrics["MedAPE"]
        - log_metrics["MedAPE"]
    )

    hit_change = (
        log_metrics["HitRate_15"]
        - baseline_metrics["HitRate_15"]
    )

    print(
        f"Снижение MAE: {mae_change:+.2f}%"
    )

    print(
        f"Снижение MedAPE: {medape_change:+.2f} п.п."
    )

    print(
        f"Изменение Hit Rate ±15%: "
        f"{hit_change:+.2f} п.п."
    )

    print(
        f"Общее время работы: {total_time:.2f} сек."
    )

    print(
        f"Пиковая память процесса: "
        f"{peak_memory:.2f} МиБ"
    )

    print(f"Результаты: {COMPARISON_DIR}")

    print(f"Графики: {FIGURES_DIR}")


if __name__ == "__main__":
    main()