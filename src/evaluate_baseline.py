"""
Оценка качества базовой модели Ridge Regression.

Проект AutoValue AI.
Задача 8.1.4.

Запуск:

python -m src.evaluate_baseline
"""

import json

from datetime import date
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import polars as pl

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.baseline import build_ridge_model

from src.splits import load_features

from src.train_baseline import (
    align_targets,
    load_training_targets,
    get_memory_usage,
)


# ============================================================
# 1. НАСТРОЙКИ
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "interim"

REPORT_DIR = ROOT / "docs" / "reports" / "baseline"

FIGURES_DIR = REPORT_DIR / "figures"

ARTIFACTS_DIR = ROOT / "artifacts" / "baseline"

TRAIN_SIZE = 5000

VALIDATION_SIZE = 207195

RANDOM_STATE = 42


# ============================================================
# 2. РАСЧЁТ МЕТРИК
# ============================================================

def calculate_metrics(y_true, y_pred):
    """
    Рассчитывает показатели качества регрессии.

    Процентные метрики возвращаются в процентах.
    """

    y_true = np.asarray(y_true, dtype=np.float64)

    y_pred = np.asarray(y_pred, dtype=np.float64)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError(
            "Ожидаются одномерные массивы"
        )

    if len(y_true) != len(y_pred):
        raise ValueError(
            "Размеры массивов не совпадают"
        )

    if len(y_true) == 0:
        raise ValueError(
            "Получены пустые массивы"
        )

    if not np.isfinite(y_true).all():
        raise ValueError(
            "Некорректные фактические цены"
        )

    if not np.isfinite(y_pred).all():
        raise ValueError(
            "Некорректные прогнозы"
        )

    if np.any(y_true <= 0):
        raise ValueError(
            "Фактические цены должны быть положительными"
        )

    # Абсолютная ошибка
    absolute_error = np.abs(y_true - y_pred)

    # Относительная ошибка
    relative_error = absolute_error / y_true

    # MAE
    mae = mean_absolute_error(y_true, y_pred)

    # RMSE
    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    # R² определён при наличии вариации цен
    if len(y_true) >= 2 and np.ptp(y_true) > 0:
        r2 = float(r2_score(y_true, y_pred))
    else:
        r2 = None

    # Медианная процентная ошибка
    medape = np.median(relative_error) * 100

    # Попадание в допустимые диапазоны
    hit_rate_10 = np.mean(
        relative_error <= 0.10
    ) * 100

    hit_rate_15 = np.mean(
        relative_error <= 0.15
    ) * 100

    hit_rate_20 = np.mean(
        relative_error <= 0.20
    ) * 100

    # Неположительные прогнозы
    non_positive_rate = np.mean(
        y_pred <= 0
    ) * 100

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": r2,
        "MedAPE": float(medape),
        "HitRate_10": float(hit_rate_10),
        "HitRate_15": float(hit_rate_15),
        "HitRate_20": float(hit_rate_20),
        "NonPositiveRate": float(non_positive_rate),
    }


# ============================================================
# 3. ЗАГРУЗКА ЦЕН ВАЛИДАЦИОННОЙ ВЫБОРКИ
# ============================================================

def load_validation_targets(keys):
    """
    Загружает цены автомобилей из validation.

    Допустимый период:
    январь-февраль 2025 года.
    """

    if len(keys) != VALIDATION_SIZE:
        raise ValueError(
            "Неверный размер валидационной выборки"
        )

    if keys["date"].null_count() > 0:
        raise ValueError(
            "Обнаружены отсутствующие даты"
        )

    if (
        keys["date"].min() < date(2025, 1, 1)
        or keys["date"].max() > date(2025, 2, 28)
    ):
        raise ValueError(
            "Нарушены границы валидационной выборки"
        )

    files = [
        DATA_DIR / "normalized.parquet",
        DATA_DIR / "suspicious.parquet",
    ]

    targets = (
        pl.scan_parquet(files)
        .filter(
            pl.col("date").is_between(
                date(2025, 1, 1),
                date(2025, 2, 28)
            )
        )
        .select("id", "price")
        .join(
            keys.select("id").lazy(),
            on="id",
            how="semi",
        )
        .collect(engine="streaming")
    )

    return align_targets(keys, targets)


# ============================================================
# 4. ВЫВОД МЕТРИК
# ============================================================

def print_metrics(title, metrics):

    print("\n" + "=" * 65)

    print(title)

    print("=" * 65)

    print(
        f"MAE: {metrics['MAE']:,.2f} ₽"
    )

    print(
        f"RMSE: {metrics['RMSE']:,.2f} ₽"
    )

    if metrics["R2"] is not None:
        print(
            f"R²: {metrics['R2']:.4f}"
        )
    else:
        print("R²: не определён")

    print(
        f"MedAPE: {metrics['MedAPE']:.2f}%"
    )

    print(
        f"Hit Rate ±10%: {metrics['HitRate_10']:.2f}%"
    )

    print(
        f"Hit Rate ±15%: {metrics['HitRate_15']:.2f}%"
    )

    print(
        f"Hit Rate ±20%: {metrics['HitRate_20']:.2f}%"
    )

    print(
        "Неположительные прогнозы: "
        f"{metrics['NonPositiveRate']:.2f}%"
    )


# ============================================================
# 5. ПРОГНОЗИРОВАНИЕ ПО ЧАСТЯМ
# ============================================================

def predict_in_batches(model, X, batch_size=10000):
    """
    Прогнозирование небольшими партиями
    для уменьшения потребления памяти.
    """

    predictions = []

    total = len(X)

    for start in range(0, total, batch_size):

        batch = X.slice(start, batch_size)

        batch_predictions = model.predict(batch)

        predictions.append(batch_predictions)

        processed = min(start + batch_size, total)

        print(
            f"Обработано {processed:,} из {total:,}",
            end="\r",
            flush=True
        )

    print()

    return np.concatenate(predictions)


# ============================================================
# 6. ТАБЛИЦА РЕЗУЛЬТАТОВ
# ============================================================

def create_results_table(keys, X, actual, predicted):

    result = pd.DataFrame({
        "id": keys["id"].to_numpy(),
        "brand": X["brand"].to_list(),
        "model": X["model"].to_list(),
        "vehicle_age": X["vehicle_age"].to_numpy(),
        "km": X["km"].to_numpy(),
        "region": X["region"].to_list(),
        "actual_price": actual,
        "predicted_price": predicted,
    })

    result["error"] = (
        result["predicted_price"]
        - result["actual_price"]
    )

    result["absolute_error"] = (
        result["error"].abs()
    )

    result["percentage_error"] = (
        result["absolute_error"]
        / result["actual_price"]
        * 100
    )

    return result


# ============================================================
# 7. АНАЛИЗ ПО ГРУППАМ
# ============================================================

def group_metrics(data, group_column):

    records = []

    for name, group in data.groupby(
        group_column,
        observed=True
    ):

        metrics = calculate_metrics(
            group["actual_price"],
            group["predicted_price"]
        )

        records.append({
            group_column: str(name),
            "count": len(group),
            **metrics,
        })

    return pd.DataFrame(records)


# ============================================================
# 8. СОХРАНЕНИЕ ГРАФИКОВ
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
# 9. ПОСТРОЕНИЕ ГРАФИКОВ
# ============================================================

def build_figures(
    data,
    brand_results,
    age_results,
    price_results,
    train_metrics,
    validation_metrics
):

    sns.set_theme(
        style="whitegrid",
        font="DejaVu Sans"
    )

    # --------------------------------------------------------
    # График 1. Реальная стоимость и прогноз
    # --------------------------------------------------------

    sample = data.sample(
        n=min(10000, len(data)),
        random_state=RANDOM_STATE
    )

    plt.figure(figsize=(10, 7))

    plt.scatter(
        sample["actual_price"] / 1_000_000,
        sample["predicted_price"] / 1_000_000,
        alpha=0.25,
        s=10,
        color="royalblue"
    )

    maximum = max(
        sample["actual_price"].max(),
        sample["predicted_price"].max()
    ) / 1_000_000

    plt.plot(
        [0, maximum],
        [0, maximum],
        color="red",
        linestyle="--",
        label="Идеальный прогноз"
    )

    plt.xlabel("Цена объявления, млн ₽")

    plt.ylabel("Прогноз модели, млн ₽")

    plt.title("Ridge — цена объявления и прогноз")

    plt.legend()

    save_figure("01_actual_vs_predicted.png")


    # --------------------------------------------------------
    # График 2. Распределение ошибок
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    lower, upper = data["error"].quantile(
        [0.01, 0.99]
    )

    visible_errors = data.loc[
        data["error"].between(lower, upper),
        "error"
    ]

    plt.hist(
        visible_errors / 1000,
        bins=80,
        color="steelblue",
        edgecolor="white"
    )

    plt.axvline(
        0,
        color="red",
        linestyle="--"
    )

    plt.xlabel("Прогноз минус цена объявления, тыс. ₽")

    plt.ylabel("Количество автомобилей")

    plt.title(
        "Распределение ошибок Ridge — центральные 98%"
    )

    save_figure("02_error_distribution.png")


    # --------------------------------------------------------
    # График 3. Качество по маркам
    # --------------------------------------------------------

    top_brands = (
        brand_results
        .nlargest(15, "count")
        .sort_values("HitRate_15")
    )

    plt.figure(figsize=(11, 8))

    plt.barh(
        top_brands["brand"],
        top_brands["HitRate_15"],
        color="seagreen"
    )

    plt.xlabel("Доля прогнозов в диапазоне ±15%, %")

    plt.title(
        "Качество Ridge для 15 наиболее частых марок"
    )

    save_figure("03_quality_by_brand.png")


    # --------------------------------------------------------
    # График 4. Зависимость ошибки от возраста
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    ages = age_results.copy()

    ages["vehicle_age"] = ages["vehicle_age"].astype(float)

    ages = ages.sort_values("vehicle_age")

    plt.plot(
        ages["vehicle_age"],
        ages["MedAPE"],
        marker="o",
        color="darkorange"
    )

    plt.xlabel("Возраст автомобиля, лет")

    plt.ylabel("Медианная процентная ошибка, %")

    plt.title("Ошибка Ridge в зависимости от возраста")

    save_figure("04_error_by_age.png")


    # --------------------------------------------------------
    # График 5. Ошибка по ценовым категориям
    # --------------------------------------------------------

    plt.figure(figsize=(12, 6))

    plt.bar(
        price_results["price_group"],
        price_results["MedAPE"],
        color="slateblue"
    )

    plt.xlabel("Цена объявления")

    plt.ylabel("Медианная процентная ошибка, %")

    plt.title("Ошибка Ridge по ценовым категориям")

    plt.xticks(rotation=25, ha="right")

    save_figure("05_error_by_price.png")


    # --------------------------------------------------------
    # График 6. Сравнение обучения и валидации
    # --------------------------------------------------------

    labels = ["±10%", "±15%", "±20%"]

    train_values = [
        train_metrics["HitRate_10"],
        train_metrics["HitRate_15"],
        train_metrics["HitRate_20"],
    ]

    validation_values = [
        validation_metrics["HitRate_10"],
        validation_metrics["HitRate_15"],
        validation_metrics["HitRate_20"],
    ]

    x = np.arange(len(labels))

    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    bars_train = ax.bar(
        x - width / 2,
        train_values,
        width,
        label="Обучение",
        color="steelblue"
    )

    bars_validation = ax.bar(
        x + width / 2,
        validation_values,
        width,
        label="Валидация",
        color="darkorange"
    )

    ax.bar_label(
        bars_train,
        fmt="%.1f%%",
        padding=3
    )

    ax.bar_label(
        bars_validation,
        fmt="%.1f%%",
        padding=3
    )

    ax.set_xticks(x, labels)

    ax.set_ylim(0, 105)

    ax.set_ylabel("Доля прогнозов, %")

    ax.set_title(
        "Сравнение качества Ridge на двух выборках"
    )

    ax.legend()

    save_figure("06_train_vs_validation.png")


# ============================================================
# 10. ОСНОВНАЯ ПРОГРАММА
# ============================================================

def main():

    total_start = perf_counter()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("AUTOVALUE AI")
    print("Оценка качества Ridge Regression")
    print("=" * 65)


    # --------------------------------------------------------
    # Загрузка обучения
    # --------------------------------------------------------

    print("\n[1/8] Загрузка обучающей выборки...")

    train_keys, X_train = load_features(
        "train_initial",
        TRAIN_SIZE
    )

    y_train = load_training_targets(train_keys)

    if len(X_train) != TRAIN_SIZE:
        raise ValueError(
            "Неверный размер обучающей выборки"
        )

    print(f"Обучающих автомобилей: {len(X_train):,}")


    # --------------------------------------------------------
    # Обучение модели
    # --------------------------------------------------------

    print("\n[2/8] Обучение модели...")

    model = build_ridge_model(
        alpha=1.0,
        log_target=False
    )

    train_start = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - train_start

    print(f"Время обучения: {training_time:.3f} сек.")


    # --------------------------------------------------------
    # Загрузка валидации
    # --------------------------------------------------------

    print("\n[3/8] Загрузка валидационной выборки...")

    validation_keys, X_validation = load_features(
        "validation"
    )

    y_validation = load_validation_targets(
        validation_keys
    )

    print(
        f"Валидационных автомобилей: "
        f"{len(X_validation):,}"
    )

    print(
        f"Начало периода: "
        f"{validation_keys['date'].min()}"
    )

    print(
        f"Конец периода: "
        f"{validation_keys['date'].max()}"
    )


    # Проверяем отсутствие пересечений
    intersection = set(
        train_keys["id"].to_list()
    ).intersection(
        validation_keys["id"].to_list()
    )

    if intersection:
        raise ValueError(
            "Обнаружено пересечение выборок"
        )

    print("Пересечений ID нет.")


    # --------------------------------------------------------
    # Прогнозирование
    # --------------------------------------------------------

    print("\n[4/8] Получение прогнозов...")

    predict_start = perf_counter()

    train_predictions = model.predict(X_train)

    validation_predictions = predict_in_batches(
        model,
        X_validation,
        batch_size=10000
    )

    prediction_time = perf_counter() - predict_start

    print(
        f"Время прогнозирования: "
        f"{prediction_time:.3f} сек."
    )


    # --------------------------------------------------------
    # Расчёт общих метрик
    # --------------------------------------------------------

    print("\n[5/8] Расчёт метрик...")

    train_metrics = calculate_metrics(
        y_train,
        train_predictions
    )

    validation_metrics = calculate_metrics(
        y_validation,
        validation_predictions
    )

    print_metrics(
        "ОБУЧАЮЩАЯ ВЫБОРКА",
        train_metrics
    )

    print_metrics(
        "ВАЛИДАЦИОННАЯ ВЫБОРКА",
        validation_metrics
    )


    # --------------------------------------------------------
    # Подготовка таблиц
    # --------------------------------------------------------

    print("\n[6/8] Анализ ошибок по группам...")

    results = create_results_table(
        validation_keys,
        X_validation,
        y_validation,
        validation_predictions
    )

    # Группировка по маркам
    brand_results = group_metrics(
        results,
        "brand"
    ).sort_values(
        "count",
        ascending=False
    )

    # Группировка по возрасту
    age_results = group_metrics(
        results,
        "vehicle_age"
    )

    # Группировка по ценовым категориям
    results["price_group"] = pd.cut(
        results["actual_price"],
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
        ],
        include_lowest=True
    )

    price_results = group_metrics(
        results,
        "price_group"
    )

    # Получаем город из общего файла признаков.
    # Город не входит в 18 признаков базовой модели.
    cities = (
        pl.scan_parquet(
            ROOT / "data" / "processed" / "features.parquet"
        )
        .select("id", "city")
        .join(
            validation_keys.select("id").lazy(),
            on="id",
            how="semi",
        )
        .collect(engine="streaming")
        .to_pandas()
    )

    results = results.merge(
        cities,
        on="id",
        how="left",
        validate="one_to_one",
    )

    ekb_results = results[
        results["city"] == "Екатеринбург"
    ]

    if ekb_results.empty:
        raise ValueError(
            "Не найдены автомобили Екатеринбурга"
        )

    ekb_metrics = calculate_metrics(
        ekb_results["actual_price"],
        ekb_results["predicted_price"]
    )

    print_metrics(
        f"ЕКАТЕРИНБУРГ — {len(ekb_results):,} автомобилей",
        ekb_metrics
    )

    print("\nКачество по наиболее частым маркам:")

    print(
        brand_results[
            [
                "brand",
                "count",
                "MAE",
                "MedAPE",
                "HitRate_15"
            ]
        ].head(10).round(2).to_string(index=False)
    )


    # --------------------------------------------------------
    # Сохранение результатов
    # --------------------------------------------------------

    print("\n[7/8] Сохранение результатов...")

    metrics_summary = pd.DataFrame([
        {
            "dataset": "train",
            "count": len(X_train),
            **train_metrics
        },
        {
            "dataset": "validation",
            "count": len(X_validation),
            **validation_metrics
        },
        {
            "dataset": "ekaterinburg",
            "count": len(ekb_results),
            **ekb_metrics
        }
    ])

    metrics_summary.to_csv(
        REPORT_DIR / "metrics_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    brand_results.to_csv(
        REPORT_DIR / "metrics_by_brand.csv",
        index=False,
        encoding="utf-8-sig"
    )

    age_results.to_csv(
        REPORT_DIR / "metrics_by_age.csv",
        index=False,
        encoding="utf-8-sig"
    )

    price_results.to_csv(
        REPORT_DIR / "metrics_by_price.csv",
        index=False,
        encoding="utf-8-sig"
    )

    results.to_parquet(
        ARTIFACTS_DIR / "validation_predictions.parquet",
        index=False
    )

    summary = {
        "model": "Ridge",
        "alpha": 1.0,
        "log_target": False,
        "train_size": len(X_train),
        "validation_size": len(X_validation),
        "training_time_seconds": training_time,
        "prediction_time_seconds": prediction_time,
        "train": train_metrics,
        "validation": validation_metrics,
        "ekaterinburg": ekb_metrics,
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
            indent=4,
            allow_nan=False
        )


    # --------------------------------------------------------
    # Построение графиков
    # --------------------------------------------------------

    print("\n[8/8] Построение графиков...")

    build_figures(
        results,
        brand_results,
        age_results,
        price_results,
        train_metrics,
        validation_metrics
    )

    current_memory, peak_memory = get_memory_usage()

    total_time = perf_counter() - total_start

    print("\n" + "=" * 65)

    print("ОЦЕНКА МОДЕЛИ ЗАВЕРШЕНА")

    print("=" * 65)

    print(f"Время работы: {total_time:.2f} сек.")

    print(
        f"Текущая память процесса: "
        f"{current_memory:.2f} МиБ"
    )

    print(
        f"Пиковая память процесса: "
        f"{peak_memory:.2f} МиБ"
    )

    print(f"Результаты: {REPORT_DIR}")

    print(f"Графики: {FIGURES_DIR}")


if __name__ == "__main__":
    main()