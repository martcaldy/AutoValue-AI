"""
AutoValue AI.

Задача 8.1.6.
Исследование изменения качества моделей во времени.
"""

from datetime import date
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from src.baseline import build_ridge_model

from src.splits import (
    load_features,
    INPUT,
    WINDOWS,
    window,
)

from src.train_baseline import (
    load_training_targets,
    align_targets,
)

from src.evaluate_baseline import (
    calculate_metrics,
    predict_in_batches,
)


# ============================================================
# 1. Настройки эксперимента
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "docs" / "reports" / "temporal_analysis"

FIGURES_DIR = REPORT_DIR / "figures"

TRAIN_SIZE = 5000

ROLES = {
    "control": 166805,
    "current": 1428489,
    "validation": 207195,
}

MODEL_NAMES = {
    "Ridge": False,
    "Ridge Log": True,
}

COLORS = {
    "Ridge": "#2563EB",
    "Ridge Log": "#EA580C",
}

EXPECTED_MONTHS = pd.period_range(
    "2023-10",
    "2025-02",
    freq="M"
).astype(str).tolist()


# ============================================================
# 2. Проверка временных границ
# ============================================================

def validate_period(keys, role):

    if role not in ROLES:
        raise ValueError(
            f"Запрещённая выборка: {role}"
        )

    if len(keys) == 0:
        raise ValueError("Пустая выборка")

    if keys["date"].null_count() > 0:
        raise ValueError("Обнаружены пустые даты")

    if keys["id"].null_count() > 0:
        raise ValueError("Обнаружены пустые ID")

    if keys["id"].n_unique() != len(keys):
        raise ValueError("Обнаружены повторяющиеся ID")

    start, end = WINDOWS[role]

    start = date.fromisoformat(start)
    end = date.fromisoformat(end)

    if (
        keys["date"].min() < start
        or keys["date"].max() > end
    ):
        raise ValueError(
            f"Нарушены временные границы {role}"
        )


# ============================================================
# 3. Загрузка фактических цен
# ============================================================

def load_period_targets(keys, role):

    validate_period(keys, role)

    targets = (
        pl.scan_parquet(INPUT)
        .filter(window(role))
        .select("id", "date", "price")
        .join(
            keys.select("id", "date").lazy(),
            on=["id", "date"],
            how="semi",
        )
        .collect(engine="streaming")
    )

    return align_targets(keys, targets)


# ============================================================
# 4. Расчёт метрик
# ============================================================

def calculate_temporal_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

    metrics = calculate_metrics(
        actual,
        predicted
    )

    if np.any(actual <= 0):
        raise ValueError(
            "Фактические цены должны быть положительными"
        )

    errors = predicted - actual

    metrics.update({
        "Count": len(actual),

        "Bias": float(
            np.mean(errors)
        ),

        "UnderpredictionRate": float(
            np.mean(predicted < actual) * 100
        ),

        "MedianActualPrice": float(
            np.median(actual)
        ),

        "MedianPredictedPrice": float(
            np.median(predicted)
        ),
    })

    return metrics


# ============================================================
# 5. Группировка результатов по месяцам
# ============================================================

def monthly_metrics(
    dates,
    actual,
    predicted,
    model_name,
    role
):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if not (
        len(dates) == len(actual) == len(predicted)
    ):
        raise ValueError("Размеры массивов различаются")

    if dates.null_count() > 0:
        raise ValueError("Обнаружены пустые даты")

    months = dates.dt.strftime("%Y-%m").to_numpy()

    rows = []

    for month in np.unique(months):

        mask = months == month

        metrics = calculate_temporal_metrics(
            actual[mask],
            predicted[mask]
        )

        rows.append({
            "Month": month,
            "Model": model_name,
            "Role": role,
            **metrics
        })

    return rows


# ============================================================
# 6. Обучение двух моделей
# ============================================================

def train_models():

    print("\nЗагрузка обучающей выборки...")

    keys, X_train = load_features(
        "train_initial",
        TRAIN_SIZE
    )

    y_train = load_training_targets(keys)

    if len(X_train) != TRAIN_SIZE:
        raise ValueError(
            "Неверный размер обучающей выборки"
        )

    models = {}

    for name, log_target in MODEL_NAMES.items():

        print(f"Обучение {name}...")

        model = build_ridge_model(
            alpha=1.0,
            log_target=log_target
        )

        model.fit(X_train, y_train)

        models[name] = model

    print("Обе модели обучены.")

    return models


# ============================================================
# 7. Проверка воспроизводимости эксперимента 8.1.5
# ============================================================

def verify_validation(
    keys,
    actual,
    predicted,
    model_name
):

    folder = (
        "baseline"
        if model_name == "Ridge"
        else "ridge_log"
    )

    path = (
        ROOT
        / "artifacts"
        / folder
        / "validation_predictions.parquet"
    )

    previous = pd.read_parquet(
        path,
        columns=[
            "id",
            "actual_price",
            "predicted_price"
        ]
    )

    if (
        previous["id"].duplicated().any()
        or len(previous) != len(keys)
    ):
        raise ValueError(
            "Некорректный предыдущий эксперимент"
        )

    previous = previous.set_index("id").loc[
        keys["id"].to_numpy()
    ]

    np.testing.assert_allclose(
        actual,
        previous["actual_price"].to_numpy(),
        rtol=0,
        atol=0
    )

    np.testing.assert_allclose(
        predicted,
        previous["predicted_price"].to_numpy(),
        rtol=1e-10,
        atol=0.01
    )

    print(
        f"Результаты {model_name} совпадают "
        "с экспериментом 8.1.5."
    )


# ============================================================
# 8. Исследование одной выборки
# ============================================================

def evaluate_period(role, models):

    print("\n" + "=" * 65)
    print(f"Выборка: {role}")
    print("=" * 65)

    keys, X = load_features(role)

    validate_period(keys, role)

    if len(keys) != ROLES[role]:
        raise ValueError(
            f"Неверный размер выборки {role}"
        )

    actual = load_period_targets(keys, role)

    print(f"Автомобилей: {len(keys):,}")
    print(f"Начало: {keys['date'].min()}")
    print(f"Конец: {keys['date'].max()}")

    monthly = []
    overall = []

    for name, model in models.items():

        print(f"\nПрогнозирование {name}...")

        predicted = predict_in_batches(
            model,
            X,
            batch_size=10000
        )

        if role == "validation":

            verify_validation(
                keys,
                actual,
                predicted,
                name
            )

        metrics = calculate_temporal_metrics(
            actual,
            predicted
        )

        overall.append({
            "Role": role,
            "Model": name,
            **metrics
        })

        rows = monthly_metrics(
            keys["date"],
            actual,
            predicted,
            name,
            role
        )

        monthly.extend(rows)

        print(f"MAE: {metrics['MAE']:,.0f} ₽")
        print(f"Bias: {metrics['Bias']:+,.0f} ₽")
        print(f"MedAPE: {metrics['MedAPE']:.2f}%")
        print(
            f"Попадание ±15%: "
            f"{metrics['HitRate_15']:.2f}%"
        )

    return monthly, overall


# ============================================================
# 9. Проверка полноты исследования
# ============================================================

def verify_results(data):

    if len(data) != 34:
        raise ValueError(
            "Ожидалось 34 строки результатов"
        )

    for name in MODEL_NAMES:

        part = data[
            data["Model"] == name
        ].sort_values("Month")

        if part["Month"].tolist() != EXPECTED_MONTHS:
            raise ValueError(
                f"Нарушена последовательность месяцев {name}"
            )

        if part["Count"].sum() != sum(ROLES.values()):
            raise ValueError(
                f"Неверное количество автомобилей {name}"
            )

        for role, expected in ROLES.items():

            count = part.loc[
                part["Role"] == role,
                "Count"
            ].sum()

            if count != expected:
                raise ValueError(
                    f"Ошибка количества строк {role}"
                )

    counts = data.pivot(
        index="Month",
        columns="Model",
        values="Count"
    )

    if not (
        counts["Ridge"] == counts["Ridge Log"]
    ).all():
        raise ValueError(
            "Модели оценивались на разных объёмах данных"
        )

    print("\nПроверка полноты успешно пройдена.")


# ============================================================
# 10. Построение графиков
# ============================================================

def build_figures(data):

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    charts = [
        (
            "MAE",
            "Средняя абсолютная ошибка",
            "Рубли",
            "01_mae"
        ),
        (
            "MedAPE",
            "Медианная процентная ошибка",
            "Проценты",
            "02_medape"
        ),
        (
            "HitRate_15",
            "Попадание в диапазон ±15%",
            "Проценты",
            "03_hit_rate"
        ),
        (
            "Bias",
            "Систематическое смещение",
            "Рубли",
            "04_bias"
        ),
        (
            "MedianPredictedPrice",
            "Медианная стоимость автомобилей",
            "Рубли",
            "05_prices"
        ),
        (
            "UnderpredictionRate",
            "Доля заниженных прогнозов",
            "Проценты",
            "06_underprediction"
        ),
    ]

    def draw_chart(ax, metric, title, ylabel):

        x = np.arange(len(EXPECTED_MONTHS))

        for name in MODEL_NAMES:

            part = data[
                data["Model"] == name
            ].sort_values("Month")

            ax.plot(
                x,
                part[metric].to_numpy(),
                marker="o",
                markersize=4,
                linewidth=2,
                color=COLORS[name],
                label=name
            )

        if metric == "MedianPredictedPrice":

            reference = data[
                data["Model"] == "Ridge"
            ].sort_values("Month")

            ax.plot(
                x,
                reference["MedianActualPrice"].to_numpy(),
                color="#15803D",
                linestyle="--",
                linewidth=2.5,
                label="Цена объявлений"
            )

        if metric == "Bias":

            ax.axhline(
                0,
                color="black",
                linestyle="--",
                linewidth=1
            )

        if metric in [
            "HitRate_15",
            "UnderpredictionRate"
        ]:
            ax.set_ylim(0, 100)

        for position in [2.5, 14.5]:

            ax.axvline(
                position,
                color="#64748B",
                linestyle=":",
                alpha=0.8
            )

        ax.set_title(title, fontsize=13)
        ax.set_ylabel(ylabel)

        ax.set_xticks(x)
        ax.set_xticklabels(
            EXPECTED_MONTHS,
            rotation=45,
            ha="right",
            fontsize=8
        )

        ax.ticklabel_format(
            axis="y",
            style="plain"
        )

        ax.grid(
            True,
            alpha=0.25
        )

        ax.legend(fontsize=9)

    dashboard, axes = plt.subplots(
        3,
        2,
        figsize=(18, 15)
    )

    dashboard.suptitle(
        "AutoValue AI — качество моделей без переобучения",
        fontsize=18,
        fontweight="bold"
    )

    for index, chart in enumerate(charts):

        metric, title, ylabel, filename = chart

        fig, ax = plt.subplots(
            figsize=(13, 6)
        )

        draw_chart(
            ax,
            metric,
            title,
            ylabel
        )

        fig.tight_layout()

        fig.savefig(
            FIGURES_DIR / f"{filename}.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)

        draw_chart(
            axes.flat[index],
            metric,
            title,
            ylabel
        )

    dashboard.tight_layout(
        rect=(0, 0, 1, 0.96)
    )

    dashboard.savefig(
        FIGURES_DIR / "07_dashboard.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(dashboard)

    print("Все графики сформированы.")


# ============================================================
# 11. Главная функция
# ============================================================

def main():

    start = perf_counter()

    print("=" * 65)
    print("AUTOVALUE AI")
    print("Исследование изменения качества моделей во времени")
    print("=" * 65)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    models = train_models()

    all_monthly = []
    all_overall = []

    for role in ROLES:

        monthly, overall = evaluate_period(
            role,
            models
        )

        all_monthly.extend(monthly)
        all_overall.extend(overall)

    monthly_df = pd.DataFrame(
        all_monthly
    ).sort_values(["Month", "Model"])

    overall_df = pd.DataFrame(all_overall)

    verify_results(monthly_df)

    monthly_df.to_csv(
        REPORT_DIR / "monthly_metrics.csv",
        index=False,
        encoding="utf-8-sig",
        sep=";",
        decimal=","
    )

    overall_df.to_csv(
        REPORT_DIR / "period_metrics.csv",
        index=False,
        encoding="utf-8-sig",
        sep=";",
        decimal=","
    )

    build_figures(monthly_df)

    print("\n" + "=" * 65)
    print("РЕЗУЛЬТАТЫ ПО МЕСЯЦАМ")
    print("=" * 65)

    columns = [
        "Month",
        "Model",
        "Count",
        "MAE",
        "MedAPE",
        "HitRate_15",
        "Bias",
        "UnderpredictionRate"
    ]

    print(
        monthly_df[columns]
        .round(2)
        .to_string(index=False)
    )

    print("\nРезультаты по выборкам")

    print(
        overall_df[
            [
                "Role",
                "Model",
                "Count",
                "MAE",
                "MedAPE",
                "HitRate_15",
                "Bias"
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("ИССЛЕДОВАНИЕ ЗАВЕРШЕНО")
    print("=" * 65)

    print(f"Периодов: {len(EXPECTED_MONTHS)}")
    print(f"Моделей: {len(models)}")
    print(f"Автомобилей на модель: {sum(ROLES.values()):,}")
    print(f"Каталог результатов: {REPORT_DIR}")
    print(f"Время выполнения: {perf_counter() - start:.2f} сек.")


if __name__ == "__main__":
    main()