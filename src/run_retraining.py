"""
AutoValue AI.

Исследование эффективности полного
переобучения нейронной сети MLP-F.
"""

import argparse
import gc
import json

from datetime import datetime
from time import perf_counter

from importlib.metadata import version

import numpy as np
import pandas as pd

from pycaret.regression import RegressionExperiment

from sklearn.model_selection import TimeSeriesSplit

from threadpoolctl import threadpool_limits

from src.retraining import (
    ROOT,
    DIR,
    PROTOCOL,
    WINDOWS,
    TRAIN_SIZE,
    BASELINE_RUN,
    verify_inputs,
    prepare_training_data,
    validate_separation,
    improvement,
)

from src.splits import sha, MODEL

from src.persistence import (
    validation,
    write_json,
    digest,
)

from src.pycaret_candidates import candidates

from src.pycaret_compare import (
    forecast,
    eligible,
)

from src.train_mlp import score

from src.evaluate_mlp import add_cities

from src.train_baseline import get_memory_usage


# ============================================================
# 1. Каталоги результатов
# ============================================================

REPORT_ROOT = (
    ROOT / "docs" / "reports" / "retraining"
)

ARTIFACT_ROOT = (
    ROOT / "artifacts" / "retraining"
)

MODEL_ROOT = (
    ROOT / "models" / "retraining"
)


def header(text):

    print()
    print("=" * 72)
    print(text)
    print("=" * 72)


def print_metrics(metrics):

    print(f"MAE: {metrics['MAE']:,.0f} ₽")

    print(f"RMSE: {metrics['RMSE']:,.0f} ₽")

    print(f"R²: {metrics['R2']:.4f}")

    print(f"MedAPE: {metrics['MedAPE']:.2f}%")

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

    print(f"Bias: {metrics['Bias']:,.0f} ₽")

    print(
        f"Заниженные прогнозы: "
        f"{metrics['UnderpredictionRate']:.2f}%"
    )

    print(
        f"Неположительных прогнозов: "
        f"{metrics['NonPositiveCount']}"
    )


# ============================================================
# 2. Проверка исходной модели A
# ============================================================

def load_baseline_info():

    report = (

        ROOT

        / "docs"

        / "reports"

        / "pycaret"

        / BASELINE_RUN

        / "metrics.json"

    )

    info = json.loads(
        report.read_text(encoding="utf-8")
    )

    if (
        info["winner"] != "MLP_F"
        or info["run"] != BASELINE_RUN
        or info["training_rows"] != TRAIN_SIZE
    ):

        raise ValueError(
            "Некорректная исходная модель"
        )

    if sha(
        ROOT / "requirements-pycaret.lock"
    ) != info["lock_sha256"]:

        raise ValueError(
            "Изменился файл зависимостей PyCaret"
        )

    model_path = (

        ROOT

        / "models"

        / "pycaret"

        / BASELINE_RUN

        / "winner.pkl"

    )

    if sha(model_path) != info["model_sha256"]:

        raise ValueError(
            "Контрольная сумма модели A не совпадает"
        )

    return info, model_path


# ============================================================
# 3. Создание нейронной сети
# ============================================================

def create_network():

    pool = candidates()

    networks = [

        model

        for model in pool

        if type(model).__name__ == "MLP_F"

    ]

    if len(networks) != 1:

        raise ValueError(
            "Не найдена нейронная сеть MLP-F"
        )

    network = networks[0]

    estimator = network.regressor[
        "regressor"
    ]

    if (

        estimator.hidden_layer_sizes != (128, 64)

        or estimator.max_iter != 24

        or estimator.learning_rate_init != 0.0005

        or estimator.batch_size != 128

        or estimator.alpha != 0.001

        or estimator.random_state != 42

        or not estimator.shuffle

        or estimator.early_stopping

    ):

        raise ValueError(
            "Изменились параметры MLP-F"
        )

    return network


# ============================================================
# 4. Обучение через PyCaret
# ============================================================

def fit_network(keys, X, y):

    data = X.to_pandas()

    if list(data.columns) != list(MODEL):

        raise ValueError(
            "Некорректная схема признаков"
        )

    data["price"] = y

    dates = pd.to_datetime(
        keys["date"].to_numpy()
    )

    # Последний месяц — внутренний holdout.
    # При finalize_model он вернётся в обучение.

    last_month = dates.max().to_period("M")

    mask = (

        dates.to_period("M")

        < last_month

    )

    train = data.loc[mask].copy()

    holdout = data.loc[~mask].copy()

    if train.empty or holdout.empty:

        raise ValueError(
            "Ошибка внутреннего разделения"
        )

    print(
        f"Внутренняя обучающая часть: "
        f"{len(train):,}"
    )

    print(
        f"Внутренний holdout: "
        f"{len(holdout):,}"
    )

    experiment = RegressionExperiment()

    experiment.setup(

        data=train,

        test_data=holdout,

        target="price",

        preprocess=False,

        data_split_shuffle=False,

        fold_shuffle=False,

        fold_strategy=TimeSeriesSplit(
            n_splits=2
        ),

        session_id=42,

        n_jobs=1,

        html=False,

        verbose=False,

        system_log=False,

        memory=False,

    )

    if not experiment.get_config(
        "X_train"
    ).index.equals(train.index):

        raise ValueError(
            "PyCaret изменил порядок обучения"
        )

    if not experiment.get_config(
        "X_test"
    ).index.equals(holdout.index):

        raise ValueError(
            "PyCaret изменил порядок holdout"
        )

    network = create_network()

    print("Начинается полное обучение MLP-F...")

    model = experiment.finalize_model(

        network,

        model_only=True,

    )

    scaler = (

        model.regressor_["preprocessing"]

        ["columns"]

        .named_transformers_["numeric"]

        ["scaler"]

    )

    if not np.all(
        scaler.n_samples_seen_ == TRAIN_SIZE
    ):

        raise ValueError(
            "Использована неполная обучающая выборка"
        )

    estimator = model.regressor_[
        "regressor"
    ]

    if estimator.n_iter_ != 24:

        raise ValueError(
            "Нейросеть выполнила не все эпохи"
        )

    return experiment, model


# ============================================================
# 5. Основной эксперимент
# ============================================================

def run(name, run_id):

    if not run_id.isdigit():

        raise ValueError(
            "Некорректный идентификатор запуска"
        )

    if name not in WINDOWS:

        raise ValueError(
            "Некорректное имя модели"
        )

    started = perf_counter()

    report_dir = REPORT_ROOT / run_id / name

    artifact_dir = ARTIFACT_ROOT / run_id / name

    model_dir = MODEL_ROOT / run_id / name

    if (report_dir / "metrics.json").exists():

        raise FileExistsError(
            "Эксперимент уже завершён"
        )

    for folder in [
        report_dir,
        artifact_dir,
        model_dir,
    ]:

        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    header(
        f"AUTOVALUE AI — ПЕРЕОБУЧЕНИЕ {name}"
    )

    print(f"ID запуска: {run_id}")

    print(f"Протокол: {PROTOCOL}")

    print(f"Модель: {name}")

    print(
        f"Период: {WINDOWS[name][0]} "
        f"— {WINDOWS[name][1]}"
    )

    # --------------------------------------------------------

    print("\n[1/8] Проверка исходных файлов...")

    verify_inputs()

    baseline_info, _ = load_baseline_info()

    baseline_metrics = baseline_info[
        "validation"
    ]["MLP_F"]

    print("Проверки успешно пройдены.")

    print(
        f"MAE исходной модели: "
        f"{baseline_metrics['MAE']:,.0f} ₽"
    )

    # --------------------------------------------------------

    print("\n[2/8] Подготовка данных...")

    keys, X_train, y_train = (
        prepare_training_data(name)
    )

    print(f"Автомобилей: {len(keys):,}")

    print(f"Признаков: {X_train.width}")

    print(f"Начало: {keys['date'].min()}")

    print(f"Конец: {keys['date'].max()}")

    print(
        f"Средняя цена: "
        f"{np.mean(y_train):,.0f} ₽"
    )

    print(
        f"Медианная цена: "
        f"{np.median(y_train):,.0f} ₽"
    )

    keys_path = artifact_dir / "training_keys.parquet"

    keys.write_parquet(keys_path)

    # --------------------------------------------------------

    print("\n[3/8] Проверка валидационной выборки...")

    validation_keys, X_validation, y_validation = (
        validation()
    )

    y_validation = np.asarray(
        y_validation
    ).reshape(-1)

    if len(validation_keys) != 207195:

        raise ValueError(
            "Изменился размер валидации"
        )

    validate_separation(

        keys["id"].to_list(),

        validation_keys["id"].to_list(),

    )

    if (
        keys["date"].max()
        >= validation_keys["date"].min()
    ):

        raise ValueError(
            "Обнаружена временная утечка"
        )

    print(
        f"Автомобилей валидации: "
        f"{len(validation_keys):,}"
    )

    print("Пересечения ID отсутствуют.")

    X_validation = X_validation.to_pandas()

    # --------------------------------------------------------

    print("\n[4/8] Обучение нейронной сети...")

    memory_before, _ = get_memory_usage()

    fit_start = perf_counter()

    experiment, model = fit_network(
        keys,
        X_train,
        y_train,
    )

    fit_seconds = perf_counter() - fit_start

    memory_after, peak_memory = get_memory_usage()

    estimator = model.regressor_[
        "regressor"
    ]

    parameters_count = int(

        sum(
            layer.size
            for layer in estimator.coefs_
        )

        + sum(
            bias.size
            for bias in estimator.intercepts_
        )

    )

    print("\nОбучение завершено.")

    print(
        f"Время обучения: {fit_seconds:.2f} сек."
    )

    print(
        f"Количество эпох: {estimator.n_iter_}"
    )

    print(
        f"Входных признаков: "
        f"{estimator.n_features_in_:,}"
    )

    print(
        f"Обучаемых параметров: "
        f"{parameters_count:,}"
    )

    print(
        f"Пиковая память: "
        f"{peak_memory:.2f} МиБ"
    )

    print("\nИзменение Loss по эпохам:")

    for epoch, loss in enumerate(
        estimator.loss_curve_,
        start=1,
    ):

        print(
            f"Эпоха {epoch:02d} | "
            f"Loss: {loss:.8f}"
        )

    # --------------------------------------------------------

    print("\n[5/8] Проверка на данных 2025 года...")

    prediction_start = perf_counter()

    predictions = forecast(

        experiment,

        model,

        X_validation,

    )

    prediction_seconds = (
        perf_counter() - prediction_start
    )

    if not eligible(
        predictions,
        len(y_validation),
    ):

        raise ValueError(
            "Некорректные прогнозы модели"
        )

    metrics = score(
        y_validation,
        predictions,
    )

    header("РОССИЯ")

    print_metrics(metrics)

    # --------------------------------------------------------

    print("\n[6/8] Анализ Екатеринбурга...")

    results = pd.DataFrame({

        "id": validation_keys["id"].to_numpy(),

        "actual_price": y_validation,

        "predicted_price": predictions,

    })

    results["error"] = (

        results["predicted_price"]

        - results["actual_price"]

    )

    results["absolute_error"] = (
        results["error"].abs()
    )

    results["percentage_error"] = (

        results["absolute_error"]

        / results["actual_price"]

        * 100

    )

    results = add_cities(
        results,
        validation_keys,
    )

    ekb = results.loc[
        results["city"] == "Екатеринбург"
    ]

    if len(ekb) != 6094:

        raise ValueError(
            "Изменился размер выборки Екатеринбурга"
        )

    ekb_metrics = score(

        ekb["actual_price"].to_numpy(),

        ekb["predicted_price"].to_numpy(),

    )

    header("ЕКАТЕРИНБУРГ")

    print(f"Автомобилей: {len(ekb):,}")

    print_metrics(ekb_metrics)

    # --------------------------------------------------------

    print("\n[7/8] Сохранение модели...")

    model_stem = str(
        model_dir / "model"
    )

    experiment.save_model(

        model,

        model_stem,

        verbose=False,

    )

    model_path = model_dir / "model.pkl"

    model_sha = sha(model_path)

    write_json(

        model_dir / "metadata.json",

        {

            "name": name,

            "run_id": run_id,

            "protocol": PROTOCOL,

            "sha256": model_sha,

            "training_rows": TRAIN_SIZE,

            "features": list(MODEL),

        },

    )

    if sha(model_path) != model_sha:

        raise ValueError(
            "Повреждён файл модели"
        )

    reloaded = experiment.load_model(

        model_stem,

        verbose=False,

    )

    repeated = forecast(

        experiment,

        reloaded,

        X_validation,

    )

    reload_diff = float(

        np.max(

            np.abs(
                repeated - predictions
            )

        )

    )

    if not np.isfinite(reload_diff) or reload_diff > 0.01:

        raise ValueError(
            "После загрузки изменились прогнозы"
        )

    print(
        f"Максимальное расхождение: "
        f"{reload_diff:.8f} ₽"
    )

    predictions_path = (

        artifact_dir

        / "validation_predictions.parquet"

    )

    results.to_parquet(
        predictions_path,
        index=False,
    )

    # --------------------------------------------------------

    print("\n[8/8] Сохранение результатов...")

    mae_improvement = improvement(

        baseline_metrics["MAE"],

        metrics["MAE"],

    )

    total_seconds = perf_counter() - started

    info = {

        "run_id": run_id,

        "protocol": PROTOCOL,

        "name": name,

        "timestamp": datetime.now().isoformat(),

        "baseline_run": BASELINE_RUN,

        "training_rows": TRAIN_SIZE,

        "training_start": str(keys["date"].min()),

        "training_end": str(keys["date"].max()),

        "validation_rows": len(y_validation),

        "epochs": int(estimator.n_iter_),

        "input_width": int(estimator.n_features_in_),

        "parameters_count": parameters_count,

        "learning_rate": estimator.learning_rate_init,

        "batch_size": estimator.batch_size,

        "hidden_layers": list(
            estimator.hidden_layer_sizes
        ),

        "random_state": estimator.random_state,

        "loss_curve": [
            float(value)
            for value in estimator.loss_curve_
        ],

        "training_seconds": fit_seconds,

        "prediction_seconds": prediction_seconds,

        "memory_before_mib": memory_before,

        "memory_after_mib": memory_after,

        "peak_memory_mib": peak_memory,

        "total_seconds": total_seconds,

        "validation": metrics,

        "ekaterinburg": ekb_metrics,

        "MAE_improvement_percent": mae_improvement,

        "model_sha256": model_sha,

        "training_keys_sha256": sha(keys_path),

        "predictions_sha256": sha(predictions_path),

        "prediction_digest": digest(predictions),

        "manifest_sha256": sha(
            DIR / "data_manifest.json"
        ),

        "lock_sha256": sha(
            ROOT / "requirements-pycaret.lock"
        ),

        "versions": {

            package: version(package)

            for package in [

                "pycaret",

                "numpy",

                "pandas",

                "scikit-learn",

                "joblib",

                "scipy",

            ]

        },

    }

    write_json(
        report_dir / "metrics.json",
        info,
    )

    header(
        f"ПЕРЕОБУЧЕНИЕ {name} ЗАВЕРШЕНО"
    )

    print(
        f"Исходная MAE: "
        f"{baseline_metrics['MAE']:,.0f} ₽"
    )

    print(
        f"Новая MAE: "
        f"{metrics['MAE']:,.0f} ₽"
    )

    print(
        f"Изменение MAE: "
        f"{mae_improvement:+.2f}%"
    )

    print(
        f"Попадание ±15%: "
        f"{metrics['HitRate_15']:.2f}%"
    )

    print(
        f"Смещение: "
        f"{metrics['Bias']:+,.0f} ₽"
    )

    print(
        f"Общее время: "
        f"{total_seconds:.2f} сек."
    )

    print(f"Модель: {model_path}")

    print(f"Отчёт: {report_dir}")

    gc.collect()


# ============================================================
# 6. Запуск
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--model",

        required=True,

        choices=["B1", "B2", "B3"],

    )

    parser.add_argument(

        "--run-id",

        required=True,

    )

    args = parser.parse_args()

    with threadpool_limits(limits=1):

        run(
            args.model,
            args.run_id,
        )


if __name__ == "__main__":

    main()