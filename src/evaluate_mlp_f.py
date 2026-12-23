"""
AutoValue AI.

Задача 8.2.5.2.

Обучение и временная валидация MLP-F.
Сравнение с первоначальной MLP.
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

from src.mlp_f import (
    build_mlp_f,
    EPOCHS,
)

from src.splits import load_features

from src.train_baseline import get_memory_usage

from src.train_mlp import score

from src.evaluate_baseline import (
    load_validation_targets,
    predict_in_batches,
    create_results_table,
    group_metrics,
)

from src.evaluate_mlp import (
    prepare_training_data,
    validate_predictions,
    validate_separation,
    add_price_groups,
    add_cities,
    print_results,
)


# ============================================================
# 1. Настройки эксперимента
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_SIZE = 5000

VALIDATION_SIZE = 207195

PREDICTION_BATCH_SIZE = 10000

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

PREVIOUS_RUN_ID = "20261223_001603_179668"

PREVIOUS_PREDICTIONS = (
    ROOT
    / "artifacts"
    / "mlp_validation"
    / PREVIOUS_RUN_ID
    / "validation_predictions.parquet"
)

REPORT_DIR = (
    ROOT
    / "docs"
    / "reports"
    / "mlp_f_validation"
    / RUN_ID
)

FIGURES_DIR = REPORT_DIR / "figures"

ARTIFACTS_DIR = (
    ROOT
    / "artifacts"
    / "mlp_f_validation"
    / RUN_ID
)


# ============================================================
# 2. Сохранение таблиц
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
# 3. Проверка сопоставимости результатов
# ============================================================

def align_previous_predictions(previous, current):

    if previous["id"].duplicated().any():

        raise ValueError(
            "Повторяющиеся ID первоначальной модели"
        )

    if current["id"].duplicated().any():

        raise ValueError(
            "Повторяющиеся ID новой модели"
        )

    if (
        previous["id"].isna().any()
        or current["id"].isna().any()
    ):

        raise ValueError(
            "Обнаружены пустые ID"
        )

    if len(previous) != len(current):

        raise ValueError(
            "Размеры выборок различаются"
        )

    if set(previous["id"]) != set(current["id"]):

        raise ValueError(
            "Наборы автомобилей различаются"
        )

    previous = (
        previous
        .set_index("id")
        .loc[current["id"]]
        .reset_index()
    )

    np.testing.assert_array_equal(
        previous["id"].to_numpy(),
        current["id"].to_numpy()
    )

    np.testing.assert_allclose(
        previous["actual_price"].to_numpy(),
        current["actual_price"].to_numpy(),
        rtol=0,
        atol=0
    )

    return previous


# ============================================================
# 4. Сравнение индивидуальных прогнозов
# ============================================================

def compare_predictions(previous, current):

    previous = align_previous_predictions(
        previous,
        current
    )

    old_errors = np.abs(
        previous["predicted_price"].to_numpy()
        - previous["actual_price"].to_numpy()
    )

    new_errors = np.abs(
        current["predicted_price"].to_numpy()
        - current["actual_price"].to_numpy()
    )

    actual = current["actual_price"].to_numpy()

    old_hits = old_errors <= 0.15 * actual

    new_hits = new_errors <= 0.15 * actual

    result = {

        "count": len(actual),

        "improved": int(
            np.sum(new_errors < old_errors)
        ),

        "worsened": int(
            np.sum(new_errors > old_errors)
        ),

        "unchanged": int(
            np.sum(new_errors == old_errors)
        ),

        "improved_percent": float(
            np.mean(new_errors < old_errors) * 100
        ),

        "worsened_percent": float(
            np.mean(new_errors > old_errors) * 100
        ),

        "both_hit": int(
            np.sum(old_hits & new_hits)
        ),

        "new_only_hit": int(
            np.sum(~old_hits & new_hits)
        ),

        "old_only_hit": int(
            np.sum(old_hits & ~new_hits)
        ),

        "both_miss": int(
            np.sum(~old_hits & ~new_hits)
        ),
    }

    return result


# ============================================================
# 5. Сравнение общих метрик
# ============================================================

def compare_metrics(previous, current):

    metrics = [

        "MAE",
        "RMSE",
        "R2",
        "MedAPE",
        "HitRate_10",
        "HitRate_15",
        "HitRate_20",
        "Bias",
        "UnderpredictionRate",
        "NonPositiveRate",

    ]

    rows = []

    for metric in metrics:

        old = previous[metric]

        new = current[metric]

        rows.append({

            "Metric": metric,

            "MLP_v1": old,

            "MLP_F": new,

            "Difference": new - old,

        })

    return pd.DataFrame(rows)


# ============================================================
# 6. Сохранение изображений
# ============================================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 7. Графики
# ============================================================

def build_figures(
    previous_metrics,
    current_metrics,
    results,
    price_metrics,
    comparison,
    loss_curve,
    train_metrics
):

    names = [
        "MLP v1",
        "MLP-F"
    ]

    colors = [
        "#DC2626",
        "#15803D"
    ]


    # --------------------------------------------------------
    # График № 1. Процесс обучения
    # --------------------------------------------------------

    plt.figure(figsize=(12, 6))

    epochs = np.arange(
        1,
        len(loss_curve) + 1
    )

    plt.plot(
        epochs,
        loss_curve,
        color="#2563EB",
        marker="o",
        linewidth=2
    )

    plt.xlabel("Эпоха")

    plt.ylabel("Функция потерь")

    plt.title(
        "AutoValue AI — обучение MLP-F"
    )

    plt.xticks(epochs)

    plt.grid(alpha=0.3)

    save_figure("01_loss.png")


    # --------------------------------------------------------
    # График № 2. Сравнение моделей
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 10)
    )

    charts = [

        ("MAE", "MAE, тыс. ₽", 1000),

        ("RMSE", "RMSE, тыс. ₽", 1000),

        ("R2", "Коэффициент R²", 1),

        ("MedAPE", "MedAPE, %", 1),

        ("HitRate_15", "Попадание ±15%, %", 1),

        ("Bias", "Смещение, тыс. ₽", 1000),

    ]

    for ax, chart in zip(
        axes.flat,
        charts
    ):

        metric, title, scale = chart

        values = [

            previous_metrics[metric] / scale,

            current_metrics[metric] / scale,

        ]

        bars = ax.bar(
            names,
            values,
            color=colors,
            width=0.55
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4
        )

        ax.axhline(
            0,
            color="black",
            linewidth=0.8
        )

        ax.set_title(title)

        ax.margins(y=0.2)

        ax.grid(
            axis="y",
            alpha=0.25
        )

    fig.suptitle(
        "AutoValue AI — сравнение MLP v1 и MLP-F",
        fontsize=17,
        fontweight="bold"
    )

    save_figure("02_model_comparison.png")


    # --------------------------------------------------------
    # График № 3. Сравнение индивидуальных прогнозов
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    labels = [

        "Ошибка уменьшилась",

        "Ошибка увеличилась",

        "Без изменений",

    ]

    counts = [

        comparison["improved"],

        comparison["worsened"],

        comparison["unchanged"],

    ]

    bars = plt.bar(
        labels,
        counts,
        color=[
            "#15803D",
            "#DC2626",
            "#64748B"
        ]
    )

    plt.bar_label(
        bars,
        padding=4
    )

    plt.title(
        "Изменение качества индивидуальных прогнозов"
    )

    plt.ylabel("Количество автомобилей")

    plt.margins(y=0.15)

    plt.grid(axis="y", alpha=0.25)

    save_figure("03_prediction_changes.png")


    # --------------------------------------------------------
    # График № 4. Попадание по ценовым категориям
    # --------------------------------------------------------

    plt.figure(figsize=(13, 6))

    bars = plt.bar(
        price_metrics["price_group"],
        price_metrics["HitRate_15"],
        color="#2563EB"
    )

    plt.bar_label(
        bars,
        fmt="%.2f",
        padding=4
    )

    plt.title(
        "MLP-F — точность в разных ценовых категориях"
    )

    plt.ylabel("Попадание ±15%, %")

    plt.xticks(
        rotation=25,
        ha="right"
    )

    plt.margins(y=0.2)

    plt.grid(axis="y", alpha=0.25)

    save_figure("04_hit_rate_by_price.png")


    # --------------------------------------------------------
    # График № 5. Цена объявления и прогноз
    # --------------------------------------------------------

    plt.figure(figsize=(10, 8))

    actual = results["actual_price"].to_numpy()

    predicted = results["predicted_price"].to_numpy()

    # Ограничение используется только для отображения.
    # Все автомобили участвуют в расчёте метрик.

    display_limit = 5000000

    mask = (

        (actual <= display_limit)

        & (predicted <= display_limit)

        & (predicted > 0)

    )

    if np.any(mask):

        density = plt.hexbin(

            actual[mask] / 1000000,

            predicted[mask] / 1000000,

            gridsize=80,

            bins="log",

            mincnt=1,

            cmap="viridis"

        )

        plt.colorbar(
            density,
            label="Количество автомобилей"
        )

    plt.plot(
        [0, 5],
        [0, 5],
        color="red",
        linestyle="--",
        linewidth=2,
        label="Идеальный прогноз"
    )

    plt.xlabel("Цена объявления, млн ₽")

    plt.ylabel("Оценка MLP-F, млн ₽")

    plt.title(
        "MLP-F — фактическая и прогнозируемая цена\n"
        f"Показано {int(mask.sum()):,} из {len(actual):,} автомобилей"
    )

    plt.legend()

    plt.grid(alpha=0.2)

    save_figure("05_actual_vs_predicted.png")


    # --------------------------------------------------------
    # График № 6. Обучение и валидация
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

    for ax, metric, title, scale in [

        (
            axes[0],
            "MAE",
            "Средняя абсолютная ошибка, тыс. ₽",
            1000
        ),

        (
            axes[1],
            "HitRate_15",
            "Попадание в ±15%, %",
            1
        ),

    ]:

        values = [

            train_metrics[metric] / scale,

            current_metrics[metric] / scale,

        ]

        bars = ax.bar(
            labels,
            values,
            color=["#2563EB", "#EA580C"]
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=4
        )

        ax.set_title(title)

        ax.margins(y=0.2)

        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "MLP-F — обучение и временная валидация"
    )

    save_figure("06_train_vs_validation.png")


# ============================================================
# 8. Основная программа
# ============================================================

def main():

    total_start = perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("AUTOVALUE AI")
    print("Повторная временная валидация MLP-F")
    print("=" * 70)

    print(f"Идентификатор запуска: {RUN_ID}")


    # --------------------------------------------------------
    # Этап 1. Загрузка обучения
    # --------------------------------------------------------

    print("\n[1/9] Загрузка обучающей выборки...")

    train_keys, X_train, y_train = (
        prepare_training_data()
    )

    if len(X_train) != TRAIN_SIZE:

        raise ValueError(
            "Неверный размер обучающей выборки"
        )

    print(f"Автомобилей: {len(X_train):,}")

    print(f"Исходных признаков: {X_train.width}")

    print(f"Начало: {train_keys['date'].min()}")

    print(f"Конец: {train_keys['date'].max()}")


    # --------------------------------------------------------
    # Этап 2. Загрузка валидации
    # --------------------------------------------------------

    print("\n[2/9] Загрузка данных 2025 года...")

    validation_keys, X_validation = load_features(
        "validation"
    )

    y_validation = load_validation_targets(
        validation_keys
    )

    if len(X_validation) != VALIDATION_SIZE:

        raise ValueError(
            "Неверное количество проверочных автомобилей"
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

    print(
        f"Автомобилей: "
        f"{len(X_validation):,}"
    )

    print("Пересечения ID отсутствуют.")


    # --------------------------------------------------------
    # Этап 3. Создание модели
    # --------------------------------------------------------

    print("\n[3/9] Создание MLP-F...")

    model = build_mlp_f()

    network = model.regressor["regressor"]

    print(f"Скрытые слои: {network.hidden_layer_sizes}")

    print(f"Скорость обучения: {network.learning_rate_init}")

    print(f"Эпох: {network.max_iter}")

    print(f"Перемешивание: {network.shuffle}")

    print(f"Размер партии: {network.batch_size}")


    # --------------------------------------------------------
    # Этап 4. Обучение
    # --------------------------------------------------------

    print("\n[4/9] Обучение нейронной сети...")

    memory_before, _ = get_memory_usage()

    training_start = perf_counter()

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        model.fit(
            X_train,
            y_train
        )

    training_time = (
        perf_counter() - training_start
    )

    memory_after, peak_memory = get_memory_usage()

    warning_messages = [

        f"{item.category.__name__}: {item.message}"

        for item in caught

    ]

    for message in warning_messages:

        print(message)

    trained_network = model.regressor_["regressor"]

    if trained_network.n_iter_ != EPOCHS:

        raise ValueError(
            "Нарушено количество эпох"
        )

    if not np.isfinite(
        trained_network.loss_curve_
    ).all():

        raise ValueError(
            "Некорректная функция потерь"
        )

    input_width = int(
        trained_network.coefs_[0].shape[0]
    )

    if input_width != 394:

        raise ValueError(
            f"Ожидалось 394 входа, получено {input_width}"
        )

    print(
        f"Количество входов: {input_width}"
    )

    print(
        f"Время обучения: {training_time:.3f} сек."
    )

    print(
        f"Память до обучения: {memory_before:.2f} МиБ"
    )

    print(
        f"Память после обучения: {memory_after:.2f} МиБ"
    )

    print(
        f"Пиковая память: {peak_memory:.2f} МиБ"
    )

    for epoch, loss in enumerate(
        trained_network.loss_curve_,
        start=1
    ):

        print(
            f"Эпоха {epoch:02d}: "
            f"loss = {loss:.8f}"
        )


    # --------------------------------------------------------
    # Этап 5. Прогнозирование
    # --------------------------------------------------------

    print("\n[5/9] Прогнозирование...")

    prediction_start = perf_counter()

    train_predictions = model.predict(
        X_train
    )

    validation_predictions = predict_in_batches(
        model,
        X_validation,
        batch_size=PREDICTION_BATCH_SIZE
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
    # Этап 6. Расчёт метрик
    # --------------------------------------------------------

    print("\n[6/9] Расчёт показателей качества...")

    train_metrics = score(
        y_train,
        train_predictions
    )

    validation_metrics = score(
        y_validation,
        validation_predictions
    )

    print_results(
        "MLP-F — ОБУЧЕНИЕ",
        train_metrics
    )

    print_results(
        "MLP-F — ВАЛИДАЦИЯ",
        validation_metrics
    )


    # --------------------------------------------------------
    # Этап 7. Анализ ошибок
    # --------------------------------------------------------

    print("\n[7/9] Анализ ошибок по группам...")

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

    if len(ekb) != 6094:

        raise ValueError(
            "Изменилось количество автомобилей Екатеринбурга"
        )

    ekb_metrics = score(
        ekb["actual_price"],
        ekb["predicted_price"]
    )

    print_results(
        "MLP-F — ЕКАТЕРИНБУРГ",
        ekb_metrics
    )

    print("\nРезультаты по ценовым категориям")

    print(

        price_metrics[
            [
                "price_group",
                "count",
                "MAE",
                "MedAPE",
                "HitRate_15"
            ]
        ]

        .round(2)

        .to_string(index=False)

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
        ]

        .head(10)

        .round(0)

        .to_string(index=False)

    )


    # --------------------------------------------------------
    # Этап 8. Сравнение с предыдущей нейросетью
    # --------------------------------------------------------

    print("\n[8/9] Сравнение MLP v1 и MLP-F...")

    if not PREVIOUS_PREDICTIONS.exists():

        raise FileNotFoundError(
            PREVIOUS_PREDICTIONS
        )

    previous = pd.read_parquet(
        PREVIOUS_PREDICTIONS
    )

    previous = align_previous_predictions(
        previous,
        results
    )

    validate_predictions(
        previous["actual_price"],
        previous["predicted_price"]
    )

    previous_metrics = score(
        previous["actual_price"],
        previous["predicted_price"]
    )

    comparison = compare_predictions(
        previous,
        results
    )

    comparison_table = compare_metrics(
        previous_metrics,
        validation_metrics
    )

    print("\nСравнение показателей качества")

    print(

        comparison_table

        .round(4)

        .to_string(index=False)

    )

    mae_improvement = (

        1

        - validation_metrics["MAE"]

        / previous_metrics["MAE"]

    ) * 100

    hit_improvement = (

        validation_metrics["HitRate_15"]

        - previous_metrics["HitRate_15"]

    )

    print(
        f"\nИзменение MAE в сторону улучшения: "
        f"{mae_improvement:+.2f}%"
    )

    print(
        f"Изменение HitRate ±15%: "
        f"{hit_improvement:+.2f} п.п."
    )

    print(
        f"Улучшено прогнозов: "
        f"{comparison['improved']:,}"
    )

    print(
        f"Ухудшено прогнозов: "
        f"{comparison['worsened']:,}"
    )

    print(
        f"Без изменений: "
        f"{comparison['unchanged']:,}"
    )

    print(
        f"Доля улучшенных прогнозов: "
        f"{comparison['improved_percent']:.2f}%"
    )

    print(
        f"Новых попаданий в ±15%: "
        f"{comparison['new_only_hit']:,}"
    )

    print(
        f"Потерянных попаданий в ±15%: "
        f"{comparison['old_only_hit']:,}"
    )


    # --------------------------------------------------------
    # Этап 9. Сохранение результатов
    # --------------------------------------------------------

    print("\n[9/9] Сохранение результатов...")

    results.to_parquet(
        ARTIFACTS_DIR / "validation_predictions.parquet",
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

    save_csv(
        comparison_table,
        "model_comparison.csv"
    )

    build_figures(
        previous_metrics,
        validation_metrics,
        results,
        price_metrics,
        comparison,
        trained_network.loss_curve_,
        train_metrics
    )

    positive_predictions = (

        train_metrics["NonPositiveCount"] == 0

        and validation_metrics["NonPositiveCount"] == 0

    )

    if not positive_predictions:

        print(
            "\nВНИМАНИЕ! "
            "Найдены неположительные прогнозы."
        )

    summary = {

        "run_id": RUN_ID,

        "previous_run_id": PREVIOUS_RUN_ID,

        "model": "AutoValue MLP-F",

        "parameters": {

            "hidden_layer_sizes": list(
                trained_network.hidden_layer_sizes
            ),

            "learning_rate_init": (
                trained_network.learning_rate_init
            ),

            "epochs": trained_network.n_iter_,

            "batch_size": trained_network.batch_size,

            "alpha": trained_network.alpha,

            "random_state": trained_network.random_state,

            "shuffle": trained_network.shuffle,

            "listing_year_used": False,
        },

        "input_width": input_width,

        "training_seconds": training_time,

        "prediction_seconds": prediction_time,

        "peak_memory_mib": peak_memory,

        "warnings": warning_messages,

        "loss_curve": [
            float(value)
            for value in trained_network.loss_curve_
        ],

        "train": train_metrics,

        "validation": validation_metrics,

        "ekaterinburg": ekb_metrics,

        "previous_model": previous_metrics,

        "comparison": comparison,

        "mae_improvement_percent": mae_improvement,

        "hit_improvement_pp": hit_improvement,

        "positive_predictions": positive_predictions,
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

    print("\n" + "=" * 70)

    print("ВАЛИДАЦИЯ MLP-F ЗАВЕРШЕНА")

    print("=" * 70)

    print(
        f"Общее время: "
        f"{perf_counter() - total_start:.2f} сек."
    )

    print(f"Отчёты: {REPORT_DIR}")

    print(f"Прогнозы: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()