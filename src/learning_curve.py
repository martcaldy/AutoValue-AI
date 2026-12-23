"""
AutoValue AI.

Задача 8.3.
Исследование влияния объёма обучения.
"""

import argparse
import json
import warnings
import gc
import math

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from threadpoolctl import threadpool_limits

from src.learning_curve_data import (
    SIZES,
    CURVE_DIR,
    load_curve_features,
)

from src.mlp_f import (
    build_mlp_f,
    EPOCHS,
    BATCH_SIZE,
)

from src.splits import (
    ROOT,
    sha,
    load_features,
)

from src.train_baseline import (
    load_training_targets,
    get_memory_usage,
)

from src.evaluate_baseline import (
    load_validation_targets,
    predict_in_batches,
    create_results_table,
)

from src.evaluate_mlp import (
    validate_predictions,
    validate_separation,
    add_cities,
    add_price_groups,
    print_results,
)

from src.train_mlp import score

from src.persistence import (
    write_json,
    versions,
    digest,
)

from src.diagnose_mlp import observe


# ============================================================
# 1. Настройки
# ============================================================

VALIDATION_SIZE = 207195

VALIDATION_BATCH_SIZE = 10000


# ============================================================
# 2. Внутренняя временная диагностика
# ============================================================

def internal_diagnostics(
    keys,
    X,
    y,
    report_dir
):

    print("\nВнутренняя проверка по эпохам...")

    months = keys["date"].dt.month().to_numpy()

    train_mask = months < 9

    X_inner = X.filter(train_mask)

    y_inner = y[train_mask]

    # Для каждого объёма обучения используем
    # одинаковые 515 автомобилей сентября.

    small_keys, small_X = load_curve_features(
        5000
    )

    small_y = load_training_targets(
        small_keys
    )

    september = (
        small_keys["date"].dt.month().to_numpy()
        == 9
    )

    X_check = small_X.filter(september)

    y_check = small_y[september]

    if len(X_check) != 515:

        raise ValueError(
            "Изменилась внутренняя проверка"
        )

    validate_separation(
        keys.filter(train_mask)["id"].to_list(),
        small_keys.filter(september)["id"].to_list()
    )

    model = build_mlp_f()

    preprocessing = model.regressor[
        "preprocessing"
    ]

    network = model.regressor[
        "regressor"
    ]

    transformer = model.transformer

    train_matrix = preprocessing.fit_transform(
        X_inner
    )

    check_matrix = preprocessing.transform(
        X_check
    )

    target = transformer.fit_transform(
        y_inner[:, None]
    ).ravel()

    rows = []

    def record_epoch(net):

        raw = net.predict(check_matrix)

        predicted = transformer.inverse_transform(
            raw[:, None]
        ).ravel()

        metrics = score(
            y_check,
            predicted
        )

        rows.append({

            "epoch": net.n_iter_,

            "training_rows": len(X_inner),

            "loss": float(net.loss_),

            "MAE": metrics["MAE"],

            "MedAPE": metrics["MedAPE"],

            "HitRate_15": metrics["HitRate_15"],

            "Bias": metrics["Bias"],

            "NonPositiveCount": (
                metrics["NonPositiveCount"]
            ),

        })

        print(

            f"Эпоха {net.n_iter_:02d} | "

            f"Loss {net.loss_:.6f} | "

            f"MAE {metrics['MAE']:,.0f} ₽ | "

            f"HitRate {metrics['HitRate_15']:.2f}%"

        )

    observe(
        network,
        train_matrix,
        target,
        record_epoch
    )

    if len(rows) != EPOCHS:

        raise ValueError(
            "Ошибка поэпоховой диагностики"
        )

    history = pd.DataFrame(rows)

    history.to_csv(
        report_dir / "internal_epochs.csv",
        index=False,
        encoding="utf-8-sig",
        sep=";",
        decimal=","
    )

    return rows


# ============================================================
# 3. Основной эксперимент
# ============================================================

def run_experiment(size, run_id):

    total_start = perf_counter()

    if size not in SIZES:

        raise ValueError(
            "Недопустимый размер выборки"
        )

    if not run_id.isdigit():

        raise ValueError(
            "Идентификатор эксперимента должен состоять из цифр"
        )

    report_dir = (
        ROOT
        / "docs"
        / "reports"
        / "learning_curve"
        / run_id
        / str(size)
    )

    artifact_dir = (
        ROOT
        / "artifacts"
        / "learning_curve"
        / run_id
        / str(size)
    )

    model_dir = (
        ROOT
        / "models"
        / "learning_curve"
        / run_id
        / str(size)
    )

    if (report_dir / "metrics.json").exists():

        raise FileExistsError(
            "Этот эксперимент уже завершён"
        )

    for directory in (
        report_dir,
        artifact_dir,
        model_dir
    ):

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    print("=" * 70)
    print("AUTOVALUE AI")
    print("ИССЛЕДОВАНИЕ ОБЪЁМА ОБУЧЕНИЯ")
    print("=" * 70)

    print(f"Эксперимент: {run_id}")

    print(f"Автомобилей: {size:,}")


    # --------------------------------------------------------
    # Этап 1. Загрузка обучения
    # --------------------------------------------------------

    print("\n[1/8] Загрузка обучающих данных...")

    keys, X_train = load_curve_features(
        size
    )

    y_train = load_training_targets(
        keys
    )

    if len(X_train) != size:

        raise ValueError(
            "Неверный размер обучения"
        )

    print(f"Автомобилей: {len(X_train):,}")

    print(f"Признаков: {X_train.width}")

    print(f"Начало: {keys['date'].min()}")

    print(f"Конец: {keys['date'].max()}")

    print(
        f"Медианная цена: "
        f"{np.median(y_train):,.0f} ₽"
    )


    # --------------------------------------------------------
    # Этап 2. Внутренняя диагностика
    # --------------------------------------------------------

    print("\n[2/8] Диагностика по эпохам...")

    diagnostic_start = perf_counter()

    history = internal_diagnostics(
        keys,
        X_train,
        y_train,
        report_dir
    )

    diagnostic_time = (
        perf_counter() - diagnostic_start
    )

    print(
        f"Время диагностики: "
        f"{diagnostic_time:.2f} сек."
    )

    gc.collect()


    # --------------------------------------------------------
    # Этап 3. Основное обучение
    # --------------------------------------------------------

    print("\n[3/8] Основное обучение MLP-F...")

    model = build_mlp_f()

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

    memory_after, peak_fit = get_memory_usage()

    warning_messages = [

        f"{item.category.__name__}: {item.message}"

        for item in caught

    ]

    for message in warning_messages:

        print(message)

    network = model.regressor_["regressor"]

    if network.n_iter_ != EPOCHS:

        raise ValueError(
            "Неверное количество эпох"
        )

    if not np.isfinite(
        network.loss_curve_
    ).all():

        raise ValueError(
            "Некорректная функция потерь"
        )

    input_width = int(
        network.coefs_[0].shape[0]
    )

    parameters_count = int(

        sum(
            weights.size
            for weights in network.coefs_
        )

        +

        sum(
            bias.size
            for bias in network.intercepts_
        )

    )

    updates = (

        math.ceil(size / BATCH_SIZE)

        * EPOCHS

    )

    print(
        f"Количество входов: {input_width:,}"
    )

    print(
        f"Обучаемых параметров: "
        f"{parameters_count:,}"
    )

    print(
        f"Обновлений весов: {updates:,}"
    )

    print(
        f"Обучение завершено за "
        f"{training_time:.2f} сек."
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
        f"Пик процесса к концу обучения: "
        f"{peak_fit:.2f} МиБ"
    )

    for epoch, loss in enumerate(
        network.loss_curve_,
        start=1
    ):

        print(
            f"Эпоха {epoch:02d} | "
            f"Loss {loss:.8f}"
        )


    # --------------------------------------------------------
    # Этап 4. Оценка обучения
    # --------------------------------------------------------

    print("\n[4/8] Оценка обучающей выборки...")

    train_predictions = predict_in_batches(
        model,
        X_train,
        batch_size=VALIDATION_BATCH_SIZE
    )

    validate_predictions(
        y_train,
        train_predictions
    )

    train_metrics = score(
        y_train,
        train_predictions
    )

    print_results(
        "ОБУЧАЮЩАЯ ВЫБОРКА",
        train_metrics
    )

    del X_train
    del y_train
    del train_predictions

    gc.collect()


    # --------------------------------------------------------
    # Этап 5. Внешняя валидация
    # --------------------------------------------------------

    print("\n[5/8] Загрузка валидации...")

    validation_keys, X_validation = (
        load_features("validation")
    )

    y_validation = load_validation_targets(
        validation_keys
    )

    if len(X_validation) != VALIDATION_SIZE:

        raise ValueError(
            "Неверный размер валидации"
        )

    validate_separation(
        keys["id"].to_list(),
        validation_keys["id"].to_list()
    )

    if (
        keys["date"].max()
        >= validation_keys["date"].min()
    ):

        raise ValueError(
            "Нарушена хронология выборок"
        )

    print(
        f"Проверочных автомобилей: "
        f"{len(X_validation):,}"
    )

    print("Пересечения ID отсутствуют.")


    # --------------------------------------------------------
    # Этап 6. Прогнозирование
    # --------------------------------------------------------

    print("\n[6/8] Прогнозирование...")

    prediction_start = perf_counter()

    predicted = predict_in_batches(
        model,
        X_validation,
        batch_size=VALIDATION_BATCH_SIZE
    )

    prediction_time = (
        perf_counter() - prediction_start
    )

    validate_predictions(
        y_validation,
        predicted
    )

    validation_metrics = score(
        y_validation,
        predicted
    )

    print_results(
        "ВАЛИДАЦИЯ 2025",
        validation_metrics
    )

    print(
        f"Минимальный прогноз: "
        f"{predicted.min():,.0f} ₽"
    )

    print(
        f"Максимальный прогноз: "
        f"{predicted.max():,.0f} ₽"
    )


    # --------------------------------------------------------
    # Этап 7. Екатеринбург
    # --------------------------------------------------------

    print("\n[7/8] Анализ Екатеринбурга...")

    results = create_results_table(
        validation_keys,
        X_validation,
        y_validation,
        predicted
    )

    results = add_price_groups(
        results
    )

    results = add_cities(
        results,
        validation_keys
    )

    ekb = results[
        results["city"] == "Екатеринбург"
    ]

    if len(ekb) != 6094:

        raise ValueError(
            "Изменился состав выборки Екатеринбурга"
        )

    ekb_metrics = score(
        ekb["actual_price"],
        ekb["predicted_price"]
    )

    print_results(
        "ЕКАТЕРИНБУРГ",
        ekb_metrics
    )


    # --------------------------------------------------------
    # Этап 8. Сохранение результатов
    # --------------------------------------------------------

    print("\n[8/8] Сохранение результатов...")

    predictions_path = (

        artifact_dir

        / "validation_predictions.parquet"

    )

    results.to_parquet(
        predictions_path,
        index=False
    )

    model_path = model_dir / "model.joblib"

    joblib.dump(
        model,
        model_path,
        compress=3
    )

    # Проверяем повторную загрузку
    # только что созданной собственной модели.

    loaded_model = joblib.load(
        model_path
    )

    loaded_predictions = predict_in_batches(
        loaded_model,
        X_validation,
        batch_size=VALIDATION_BATCH_SIZE
    )

    np.testing.assert_allclose(
        predicted,
        loaded_predictions,
        rtol=0,
        atol=0.01
    )

    reload_diff = float(
        np.max(
            np.abs(
                predicted - loaded_predictions
            )
        )
    )

    print(
        f"Максимальное расхождение "
        f"после загрузки: {reload_diff:.8f} ₽"
    )

    _, peak_memory = get_memory_usage()

    positive = (

        train_metrics["NonPositiveCount"] == 0

        and validation_metrics["NonPositiveCount"] == 0

    )

    gap_mae = (

        validation_metrics["MAE"]

        - train_metrics["MAE"]

    )

    gap_hit = (

        train_metrics["HitRate_15"]

        - validation_metrics["HitRate_15"]

    )

    metadata = {

        "run_id": run_id,

        "model": "MLP-F",

        "training_rows": size,

        "validation_rows": VALIDATION_SIZE,

        "input_width": input_width,

        "parameters_count": parameters_count,

        "weight_updates": updates,

        "epochs": EPOCHS,

        "batch_size": BATCH_SIZE,

        "learning_rate": network.learning_rate_init,

        "random_state": network.random_state,

        "shuffle": network.shuffle,

        "hidden_layers": list(
            network.hidden_layer_sizes
        ),

        "alpha": network.alpha,

        "train": train_metrics,

        "validation": validation_metrics,

        "ekaterinburg": ekb_metrics,

        "mae_gap": gap_mae,

        "hit_gap": gap_hit,

        "positive_predictions": positive,

        "training_seconds": training_time,

        "diagnostic_seconds": diagnostic_time,

        "prediction_seconds": prediction_time,

        "peak_memory_mib": peak_memory,

        "memory_before_mib": memory_before,

        "memory_after_mib": memory_after,

        "max_reload_diff_rub": reload_diff,

        "loss_curve": [
            float(value)
            for value in network.loss_curve_
        ],

        "internal_history": history,

        "warnings": warning_messages,

        "versions": versions(),

        "training_keys_sha256": sha(
            CURVE_DIR / f"train_{size}.parquet"
        ),

        "model_sha256": sha(model_path),

        "predictions_sha256": sha(predictions_path),

        "prediction_digest": digest(predicted),

        "total_seconds": (
            perf_counter() - total_start
        ),

    }

    write_json(
        model_dir / "metadata.json",
        metadata
    )

    write_json(
        report_dir / "metrics.json",
        metadata
    )

    print("\n" + "=" * 70)

    print(
        f"ЭКСПЕРИМЕНТ {size:,} ЗАВЕРШЁН"
    )

    print("=" * 70)

    print(
        f"MAE валидации: "
        f"{validation_metrics['MAE']:,.0f} ₽"
    )

    print(
        f"HitRate ±15%: "
        f"{validation_metrics['HitRate_15']:.2f}%"
    )

    print(
        f"Пиковая память: "
        f"{peak_memory:.2f} МиБ"
    )

    print(
        f"Общее время: "
        f"{metadata['total_seconds']:.2f} сек."
    )

    print(f"Модель: {model_path}")

    print(f"Отчёт: {report_dir}")


# ============================================================
# 4. Точка входа
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--size",
        type=int,
        required=True,
        choices=SIZES
    )

    parser.add_argument(
        "--run-id",
        type=str,
        required=True
    )

    args = parser.parse_args()

    # Ограничиваем число потоков численных библиотек,
    # чтобы избежать лишних накладных расходов.

    with threadpool_limits(limits=1):

        run_experiment(
            args.size,
            args.run_id
        )


if __name__ == "__main__":

    main()