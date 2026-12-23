"""
AutoValue AI.

Задача 8.2.5.

Обучение настроенной нейронной сети MLP
и оценка качества на данных 2025 года.
"""

from datetime import datetime
from pathlib import Path
from time import perf_counter

import json
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import polars as pl

from src.selected_mlp import build_selected_mlp

from src.splits import load_features

from src.train_baseline import (
    load_training_targets,
    get_memory_usage,
)

from src.evaluate_baseline import (
    load_validation_targets,
    predict_in_batches,
    create_results_table,
    group_metrics,
)

from src.train_mlp import score


# ============================================================
# 1. Настройки эксперимента
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_SIZE = 5000

VALIDATION_SIZE = 207195

EXPECTED_EPOCHS = 15

BATCH_SIZE = 10000

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

REPORT_DIR = (
    ROOT
    / "docs"
    / "reports"
    / "mlp_validation"
    / RUN_ID
)

FIGURES_DIR = REPORT_DIR / "figures"

ARTIFACTS_DIR = (
    ROOT
    / "artifacts"
    / "mlp_validation"
    / RUN_ID
)


# ============================================================
# 2. Проверка прогнозов
# ============================================================

def validate_predictions(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=np.float64
    )

    predicted = np.asarray(
        predicted,
        dtype=np.float64
    )

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError(
            "Ожидаются одномерные массивы"
        )

    if len(actual) == 0:
        raise ValueError(
            "Получен пустой массив"
        )

    if len(actual) != len(predicted):
        raise ValueError(
            "Размеры массивов различаются"
        )

    if not np.isfinite(actual).all():
        raise ValueError(
            "Некорректные фактические цены"
        )

    if not np.isfinite(predicted).all():
        raise ValueError(
            "Некорректные прогнозы"
        )

    if np.any(actual <= 0):
        raise ValueError(
            "Фактические цены должны быть положительными"
        )


# ============================================================
# 3. Проверка независимости выборок
# ============================================================

def validate_separation(train_ids, validation_ids):

    train_ids = list(train_ids)
    validation_ids = list(validation_ids)

    if not train_ids or not validation_ids:
        raise ValueError(
            "Обнаружена пустая выборка"
        )

    if (
        pd.isna(train_ids).any()
        or pd.isna(validation_ids).any()
    ):
        raise ValueError("Обнаружены пустые ID")

    train_set = set(train_ids)

    validation_set = set(validation_ids)

    if len(train_set) != len(train_ids):
        raise ValueError(
            "Повторяющиеся ID в обучении"
        )

    if len(validation_set) != len(validation_ids):
        raise ValueError(
            "Повторяющиеся ID в валидации"
        )

    overlap = train_set.intersection(
        validation_set
    )

    if overlap:
        raise ValueError(
            f"Пересечение выборок: {len(overlap)}"
        )


# ============================================================
# 4. Загрузка и сортировка обучения
# ============================================================

def prepare_training_data():

    keys, X = load_features(
        "train_initial",
        TRAIN_SIZE
    )

    y = load_training_targets(keys)

    if len(keys) != TRAIN_SIZE:
        raise ValueError(
            "Неверный размер обучающей выборки"
        )

    if len(X) != len(y):
        raise ValueError(
            "Признаки и цены не совпадают"
        )

    # Объединяем признаки, ключи и цены.
    # Это сохраняет соответствие между автомобилем
    # и его фактической стоимостью при сортировке.

    data = (
        keys.select("id", "date")
        .hstack(X)
        .with_columns(
            pl.Series("price", y)
        )
        .sort("date", "id")
    )

    sorted_keys = data.select(
        "id",
        "date"
    )

    sorted_X = data.select(
        *X.columns
    )

    sorted_y = data["price"].to_numpy()

    return sorted_keys, sorted_X, sorted_y


# ============================================================
# 5. Ценовые категории
# ============================================================

def add_price_groups(data):

    data = data.copy()

    data["price_group"] = pd.cut(
        data["actual_price"],
        bins=[
            0,
            300000,
            500000,
            1000000,
            1500000,
            2000000,
            3000000,
            5000000,
            np.inf,
        ],
        labels=[
            "До 300 тыс.",
            "300–500 тыс.",
            "500 тыс. – 1 млн",
            "1–1,5 млн",
            "1,5–2 млн",
            "2–3 млн",
            "3–5 млн",
            "Более 5 млн",
        ],
        include_lowest=True
    )

    if data["price_group"].isna().any():
        raise ValueError(
            "Не удалось определить ценовую категорию"
        )

    return data


# ============================================================
# 6. Получение города объявления
# ============================================================

def add_cities(results, keys):

    cities = (
        pl.scan_parquet(
            ROOT
            / "data"
            / "processed"
            / "features.parquet"
        )
        .select("id", "city")
        .join(
            keys.select("id").lazy(),
            on="id",
            how="semi",
        )
        .collect(engine="streaming")
        .to_pandas()
    )

    merged = results.merge(
        cities,
        on="id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not merged["_merge"].eq("both").all():
        raise ValueError(
            "Не все объявления найдены в таблице городов"
        )

    return merged.drop(columns="_merge")


# ============================================================
# 7. Вывод метрик
# ============================================================

def print_results(title, metrics):

    print("\n" + "=" * 65)

    print(title)

    print("=" * 65)

    print(
        f"Автомобилей: "
        f"{metrics['Count']:,}"
    )

    print(
        f"MAE: "
        f"{metrics['MAE']:,.0f} ₽"
    )

    print(
        f"RMSE: "
        f"{metrics['RMSE']:,.0f} ₽"
    )

    if metrics["R2"] is not None:

        print(
            f"R²: "
            f"{metrics['R2']:.4f}"
        )

    print(
        f"MedAPE: "
        f"{metrics['MedAPE']:.2f}%"
    )

    print(
        f"Попадание ±10%: "
        f"{metrics['HitRate_10']:.2f}%"
    )

    print(
        f"Попадание ±15%: "
        f"{metrics['HitRate_15']:.2f}%"
    )

    print(
        f"Попадание ±20%: "
        f"{metrics['HitRate_20']:.2f}%"
    )

    print(
        f"Bias: "
        f"{metrics['Bias']:+,.0f} ₽"
    )

    print(
        f"Заниженные прогнозы: "
        f"{metrics['UnderpredictionRate']:.2f}%"
    )

    print(
        f"Неположительных прогнозов: "
        f"{metrics['NonPositiveCount']:,}"
    )


# ============================================================
# 8. Сохранение таблиц
# ============================================================

def save_csv(data, filename):

    data.to_csv(
        REPORT_DIR / filename,
        index=False,
        encoding="utf-8-sig",
        sep=";",
        decimal=","
    )


# ============================================================
# 9. Построение графиков
# ============================================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()


def build_figures(
    results,
    price_metrics,
    train_metrics,
    validation_metrics,
    loss_curve
):

    # --------------------------------------------------------
    # График № 1. Функция потерь
    # --------------------------------------------------------

    plt.figure(figsize=(12, 6))

    epochs = range(
        1,
        len(loss_curve) + 1
    )

    plt.plot(
        epochs,
        loss_curve,
        marker="o",
        linewidth=2,
        color="#2563EB"
    )

    plt.title(
        "AutoValue AI — обучение нейронной сети"
    )

    plt.xlabel("Эпоха")

    plt.ylabel("Функция потерь")

    plt.xticks(list(epochs))

    plt.grid(alpha=0.3)

    save_figure("01_loss.png")


    # --------------------------------------------------------
    # График № 2. Фактическая и прогнозируемая цена
    # --------------------------------------------------------

    plt.figure(figsize=(10, 8))

    actual = results["actual_price"]

    predicted = results["predicted_price"]

    density = plt.hexbin(
        actual / 1000000,
        predicted / 1000000,
        gridsize=80,
        bins="log",
        mincnt=1,
        cmap="viridis"
    )

    plt.colorbar(
        density,
        label="Количество автомобилей"
    )

    upper = max(
        actual.max(),
        predicted.max()
    ) / 1000000

    plt.plot(
        [0, upper],
        [0, upper],
        color="red",
        linestyle="--",
        linewidth=2,
        label="Идеальный прогноз"
    )

    plt.title(
        "Цена объявления и прогноз MLP"
    )

    plt.xlabel(
        "Цена объявления, млн ₽"
    )

    plt.ylabel(
        "Прогноз модели, млн ₽"
    )

    plt.legend()

    plt.grid(alpha=0.2)

    save_figure("02_actual_vs_predicted.png")


    # --------------------------------------------------------
    # График № 3. Ошибка по ценовым категориям
    # --------------------------------------------------------

    plt.figure(figsize=(13, 6))

    bars = plt.bar(
        price_metrics["price_group"],
        price_metrics["MAE"] / 1000,
        color="#2563EB"
    )

    plt.bar_label(
        bars,
        fmt="%.0f",
        padding=3
    )

    plt.title(
        "Средняя абсолютная ошибка по ценовым категориям"
    )

    plt.ylabel("MAE, тыс. ₽")

    plt.xticks(rotation=25, ha="right")

    plt.margins(y=0.15)

    plt.grid(axis="y", alpha=0.25)

    save_figure("03_mae_by_price.png")


    # --------------------------------------------------------
    # График № 4. Попадание в диапазон ±15%
    # --------------------------------------------------------

    plt.figure(figsize=(13, 6))

    bars = plt.bar(
        price_metrics["price_group"],
        price_metrics["HitRate_15"],
        color="#15803D"
    )

    plt.bar_label(
        bars,
        fmt="%.1f",
        padding=3
    )

    plt.title(
        "Доля точных оценок по ценовым категориям"
    )

    plt.ylabel("Попадание в ±15%, %")

    plt.ylim(0, 100)

    plt.xticks(rotation=25, ha="right")

    plt.grid(axis="y", alpha=0.25)

    save_figure("04_hit_rate_by_price.png")


    # --------------------------------------------------------
    # График № 5. Обучение и валидация
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 6)
    )

    labels = [
        "Обучение 2023",
        "Валидация 2025"
    ]

    colors = [
        "#2563EB",
        "#EA580C"
    ]

    mae_values = [
        train_metrics["MAE"] / 1000,
        validation_metrics["MAE"] / 1000
    ]

    hit_values = [
        train_metrics["HitRate_15"],
        validation_metrics["HitRate_15"]
    ]

    bars = axes[0].bar(
        labels,
        mae_values,
        color=colors
    )

    axes[0].bar_label(
        bars,
        fmt="%.1f",
        padding=3
    )

    axes[0].set_title(
        "Средняя абсолютная ошибка"
    )

    axes[0].set_ylabel(
        "Тысячи рублей"
    )

    axes[0].margins(y=0.15)

    bars = axes[1].bar(
        labels,
        hit_values,
        color=colors
    )

    axes[1].bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

    axes[1].set_title(
        "Попадание в диапазон ±15%"
    )

    axes[1].set_ylabel("Проценты")

    axes[1].set_ylim(0, 100)

    fig.suptitle(
        "AutoValue AI — обучение и валидация"
    )

    save_figure("05_train_vs_validation.png")


    # --------------------------------------------------------
    # График № 6. Распределение ошибок
    # --------------------------------------------------------

    plt.figure(figsize=(12, 6))

    percentage = results["percentage_error"]

    plt.hist(
        percentage.clip(upper=100),
        bins=50,
        color="#2563EB",
        edgecolor="white"
    )

    plt.axvline(
        15,
        color="green",
        linestyle="--",
        linewidth=2,
        label="Порог 15%"
    )

    plt.axvline(
        percentage.median(),
        color="red",
        linestyle="--",
        linewidth=2,
        label="Медианная ошибка"
    )

    plt.title(
        "Распределение абсолютной процентной ошибки"
    )

    plt.xlabel(
        "Ошибка, % (значения ≥100% объединены)"
    )

    plt.ylabel(
        "Количество автомобилей"
    )

    plt.legend()

    plt.grid(alpha=0.25)

    save_figure("06_error_distribution.png")


# ============================================================
# 10. Основная программа
# ============================================================

def main():

    total_start = perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("AUTOVALUE AI")
    print("Временная валидация нейронной сети MLP")
    print("=" * 65)

    print(f"Идентификатор запуска: {RUN_ID}")


    # --------------------------------------------------------
    # Этап 1. Обучающие данные
    # --------------------------------------------------------

    print("\n[1/8] Загрузка обучения...")

    train_keys, X_train, y_train = (
        prepare_training_data()
    )

    print(f"Автомобилей: {len(X_train):,}")

    print(f"Признаков: {X_train.width}")

    print(f"Начало: {train_keys['date'].min()}")

    print(f"Конец: {train_keys['date'].max()}")


    # --------------------------------------------------------
    # Этап 2. Проверочные данные
    # --------------------------------------------------------

    print("\n[2/8] Загрузка валидации...")

    validation_keys, X_validation = load_features(
        "validation"
    )

    y_validation = load_validation_targets(
        validation_keys
    )

    if len(X_validation) != VALIDATION_SIZE:
        raise ValueError(
            "Неверный размер валидации"
        )

    validate_separation(
        train_keys["id"].to_list(),
        validation_keys["id"].to_list()
    )

    if (
        train_keys["date"].max()
        >= validation_keys["date"].min()
    ):
        raise ValueError(
            "Нарушена хронология выборок"
        )

    print(f"Автомобилей: {len(X_validation):,}")

    print(
        f"Начало: "
        f"{validation_keys['date'].min()}"
    )

    print(
        f"Конец: "
        f"{validation_keys['date'].max()}"
    )

    print("Пересечения ID отсутствуют.")


    # --------------------------------------------------------
    # Этап 3. Создание нейросети
    # --------------------------------------------------------

    print("\n[3/8] Создание нейронной сети...")

    model = build_selected_mlp()

    print(model.regressor["regressor"])


    # --------------------------------------------------------
    # Этап 4. Обучение
    # --------------------------------------------------------

    print("\n[4/8] Обучение нейронной сети...")

    memory_before, _ = get_memory_usage()

    train_start = perf_counter()

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        model.fit(
            X_train,
            y_train
        )

    training_time = (
        perf_counter() - train_start
    )

    memory_after, peak_memory = get_memory_usage()

    warning_messages = [
        f"{item.category.__name__}: {item.message}"
        for item in caught
    ]

    for message in warning_messages:
        print(message)

    network = model.regressor_["regressor"]

    if network.n_iter_ != EXPECTED_EPOCHS:
        raise ValueError(
            "Неверное количество эпох"
        )

    if not np.isfinite(network.loss_curve_).all():
        raise ValueError(
            "Некорректная функция потерь"
        )

    print(
        f"Время обучения: "
        f"{training_time:.3f} сек."
    )

    print(
        f"Память до обучения: "
        f"{memory_before:.2f} МиБ"
    )

    print(
        f"Память после обучения: "
        f"{memory_after:.2f} МиБ"
    )

    print(
        f"Пиковая память процесса: "
        f"{peak_memory:.2f} МиБ"
    )

    print(
        f"Количество входов: "
        f"{network.coefs_[0].shape[0]}"
    )

    for epoch, loss in enumerate(
        network.loss_curve_,
        start=1
    ):

        print(
            f"Эпоха {epoch:02d}: "
            f"loss = {loss:.8f}"
        )


    # --------------------------------------------------------
    # Этап 5. Прогнозирование
    # --------------------------------------------------------

    print("\n[5/8] Прогнозирование...")

    prediction_start = perf_counter()

    train_predictions = model.predict(
        X_train
    )

    validation_predictions = predict_in_batches(
        model,
        X_validation,
        batch_size=BATCH_SIZE
    )

    prediction_time = (
        perf_counter() - prediction_start
    )

    validate_predictions(
        y_train,
        train_predictions
    )

    validate_predictions(
        y_validation,
        validation_predictions
    )

    print(
        f"Время прогнозирования: "
        f"{prediction_time:.3f} сек."
    )

    print(
        f"Минимальный прогноз: "
        f"{validation_predictions.min():,.0f} ₽"
    )

    print(
        f"Максимальный прогноз: "
        f"{validation_predictions.max():,.0f} ₽"
    )


    # --------------------------------------------------------
    # Этап 6. Метрики качества
    # --------------------------------------------------------

    print("\n[6/8] Расчёт метрик...")

    train_metrics = score(
        y_train,
        train_predictions
    )

    validation_metrics = score(
        y_validation,
        validation_predictions
    )

    print_results(
        "ОБУЧАЮЩАЯ ВЫБОРКА",
        train_metrics
    )

    print_results(
        "ВАЛИДАЦИОННАЯ ВЫБОРКА",
        validation_metrics
    )


    # --------------------------------------------------------
    # Этап 7. Анализ ошибок
    # --------------------------------------------------------

    print("\n[7/8] Анализ ошибок...")

    results = create_results_table(
        validation_keys,
        X_validation,
        y_validation,
        validation_predictions
    )

    results = add_price_groups(results)

    results = add_cities(
        results,
        validation_keys
    )

    price_metrics = group_metrics(
        results,
        "price_group"
    )

    brand_metrics = group_metrics(
        results,
        "brand"
    ).sort_values(
        "count",
        ascending=False
    )

    age_metrics = group_metrics(
        results,
        "vehicle_age"
    )

    ekb = results[
        results["city"] == "Екатеринбург"
    ]

    if ekb.empty:
        raise ValueError(
            "Не найдены автомобили Екатеринбурга"
        )

    ekb_metrics = score(
        ekb["actual_price"],
        ekb["predicted_price"]
    )

    print_results(
        "ЕКАТЕРИНБУРГ",
        ekb_metrics
    )

    print("\nКачество по ценовым категориям")

    print(
        price_metrics[
            [
                "price_group",
                "count",
                "MAE",
                "MedAPE",
                "HitRate_15",
            ]
        ].round(2).to_string(index=False)
    )

    largest_errors = results.nlargest(
        50,
        "absolute_error"
    )

    print("\n10 крупнейших ошибок модели")

    print(
        largest_errors[
            [
                "brand",
                "model",
                "vehicle_age",
                "km",
                "actual_price",
                "predicted_price",
                "error",
            ]
        ].head(10).round(0).to_string(index=False)
    )

    if (
        train_metrics["NonPositiveCount"] > 0
        or validation_metrics["NonPositiveCount"] > 0
    ):

        print(
            "\nВНИМАНИЕ! "
            "Найдены неположительные прогнозы. "
            "Модель не допускается к выпуску."
        )


    # --------------------------------------------------------
    # Этап 8. Сохранение результатов
    # --------------------------------------------------------

    print("\n[8/8] Сохранение результатов...")

    results.to_parquet(
        ARTIFACTS_DIR
        / "validation_predictions.parquet",
        index=False
    )

    save_csv(
        price_metrics,
        "metrics_by_price.csv"
    )

    save_csv(
        brand_metrics,
        "metrics_by_brand.csv"
    )

    save_csv(
        age_metrics,
        "metrics_by_age.csv"
    )

    save_csv(
        largest_errors,
        "largest_errors.csv"
    )

    build_figures(
        results,
        price_metrics,
        train_metrics,
        validation_metrics,
        network.loss_curve_
    )

    summary = {

        "run_id": RUN_ID,

        "model": "AutoValue MLP",

        "parameters": {
            "hidden_layer_sizes": list(
                network.hidden_layer_sizes
            ),
            "learning_rate_init": network.learning_rate_init,
            "epochs": network.n_iter_,
            "batch_size": network.batch_size,
            "alpha": network.alpha,
            "random_state": network.random_state,
        },

        "input_width": int(
            network.coefs_[0].shape[0]
        ),

        "training_seconds": training_time,

        "prediction_seconds": prediction_time,

        "memory_before_mib": memory_before,

        "memory_after_mib": memory_after,

        "peak_memory_mib": peak_memory,

        "warnings": warning_messages,

        "loss_curve": [
            float(value)
            for value in network.loss_curve_
        ],

        "train": train_metrics,

        "validation": validation_metrics,

        "ekaterinburg": ekb_metrics,

        "positive_predictions": (
            train_metrics["NonPositiveCount"] == 0
            and validation_metrics["NonPositiveCount"] == 0
        ),
    }

    with open(
        REPORT_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    print("\n" + "=" * 65)

    print("ВАЛИДАЦИЯ ЗАВЕРШЕНА")

    print("=" * 65)

    print(
        f"Общее время: "
        f"{perf_counter() - total_start:.2f} сек."
    )

    print(f"Отчёты: {REPORT_DIR}")

    print(f"Прогнозы: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()