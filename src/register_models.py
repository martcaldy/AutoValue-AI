"""
AutoValue AI.

Первоначальная регистрация моделей A и B в MLflow.
"""

import argparse
import json
import logging

from datetime import datetime
from importlib.metadata import version

import mlflow
import mlflow.sklearn

import numpy as np
import pandas as pd
import requests

from mlflow.tracking import MlflowClient

from mlflow.models import infer_signature

from pycaret.regression import RegressionExperiment

from threadpoolctl import threadpool_limits

from src.registry_rules import (
    MODEL_NAME,
    EXPERIMENT_NAME,
    TRACKING_URI,
    MLFLOW_VERSION,
    PROTOCOL,
    expected_stage,
    verify_predictions,
    find_existing_version,
)

from src.splits import (
    ROOT,
    DIR,
    MODEL,
    sha,
)

from src.persistence import (
    validation,
    write_json,
)

from src.pycaret_compare import forecast

from src.train_mlp import score

from src.evaluate_mlp import add_cities


BASELINE_RUN = "run_20261223_114036_706629"

RETRAINING_RUN = "20261223123830"


REPORT_DIR = (
    ROOT / "docs" / "reports" / "registry"
)


EXPECTED_SHA256 = {

    "A": (
        "b114bc3dc5b561ba2c5ce7601ac1e82b"
        "3d91b3e996c693f7e88bec9638cbe06c"
    ),

    "B": (
        "33fa8d1a785d94f3b9aaac2937659428"
        "de7d08df25d68dc74aed5bd3ba3ecfd7"
    ),

}


def header(text):

    print()
    print("=" * 72)
    print(text)
    print("=" * 72)


def connect():

    response = requests.get(
        TRACKING_URI + "/health",
        timeout=10,
    )

    response.raise_for_status()

    server_version = requests.get(
        TRACKING_URI + "/version",
        timeout=10,
    )

    server_version.raise_for_status()

    if server_version.text.strip() != MLFLOW_VERSION:

        raise RuntimeError(
            "Неожиданная версия сервера MLflow"
        )

    if mlflow.__version__ != MLFLOW_VERSION:

        raise RuntimeError(
            "Неожиданная версия клиента MLflow"
        )

    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_registry_uri(TRACKING_URI)

    client = MlflowClient()

    return client


def get_source(role):

    if role == "A":

        model_path = (

            ROOT
            / "models"
            / "pycaret"
            / BASELINE_RUN
            / "winner.pkl"

        )

        report_path = (

            ROOT
            / "docs"
            / "reports"
            / "pycaret"
            / BASELINE_RUN
            / "metrics.json"

        )

        predictions_path = (

            ROOT
            / "artifacts"
            / "pycaret"
            / BASELINE_RUN
            / "predictions.parquet"

        )

        start = "2023-01-01"

        end = "2023-09-30"

        source_run = BASELINE_RUN

        prediction_column = "MLP_F"

        actual_column = "actual"

    elif role == "B":

        model_path = (

            ROOT
            / "models"
            / "retraining"
            / RETRAINING_RUN
            / "B1"
            / "model.pkl"

        )

        report_path = (

            ROOT
            / "docs"
            / "reports"
            / "retraining"
            / RETRAINING_RUN
            / "B1"
            / "metrics.json"

        )

        predictions_path = (

            ROOT
            / "artifacts"
            / "retraining"
            / RETRAINING_RUN
            / "B1"
            / "validation_predictions.parquet"

        )

        start = "2024-01-01"

        end = "2024-12-31"

        source_run = RETRAINING_RUN

        prediction_column = "predicted_price"

        actual_column = "actual_price"

    else:

        raise ValueError("Неизвестная роль модели")

    info = json.loads(
        report_path.read_text(
            encoding="utf-8"
        )
    )

    checksum = sha(model_path)

    if (

        checksum != EXPECTED_SHA256[role]

        or checksum != info["model_sha256"]

    ):

        raise ValueError(
            f"Нарушена целостность модели {role}"
        )

    if sha(predictions_path) != info["predictions_sha256"]:

        raise ValueError(
            f"Изменены прогнозы модели {role}"
        )

    if info["training_rows"] != 100000:

        raise ValueError(
            "Неожиданный размер обучения"
        )

    if role == "A":

        if (
            info["run"] != BASELINE_RUN
            or info["winner"] != "MLP_F"
        ):

            raise ValueError(
                "Некорректный эксперимент A"
            )

        metrics = info["validation"]["MLP_F"]

    else:

        if (
            info["run_id"] != RETRAINING_RUN
            or info["name"] != "B1"
        ):

            raise ValueError(
                "Некорректный эксперимент B"
            )

        metrics = info["validation"]

    return {

        "role": role,

        "model_path": model_path,

        "report_path": report_path,

        "predictions_path": predictions_path,

        "model_sha256": checksum,

        "start": start,

        "end": end,

        "source_run": source_run,

        "prediction_column": prediction_column,

        "actual_column": actual_column,

        "metrics": metrics,

    }


def read_predictions(source, keys, y):

    data = pd.read_parquet(
        source["predictions_path"]
    )

    if not np.array_equal(

        data["id"].to_numpy(),

        keys["id"].to_numpy(),

    ):

        raise ValueError(
            "Не совпадают ID валидации"
        )

    if not np.array_equal(

        data[source["actual_column"]].to_numpy(),

        y,

    ):

        raise ValueError(
            "Не совпадают фактические цены"
        )

    predictions = data[

        source["prediction_column"]

    ].to_numpy()

    computed = score(y, predictions)

    for key, value in source["metrics"].items():

        if not np.isclose(

            computed[key],

            value,

            rtol=1e-9,

        ):

            raise ValueError(
                f"Расхождение метрики {key}"
            )

    return predictions


def existing_versions(client):

    return list(

        client.search_model_versions(

            filter_string=(
                f"name='{MODEL_NAME}'"
            ),

        )

    )


def log_source(
    source,
    model,
    X,
    predictions,
    ekb_metrics,
):

    role = source["role"]

    run_name = (

        "A_MLP_F_2023"

        if role == "A"

        else "B_MLP_F_2024"

    )

    with mlflow.start_run(
        run_name=run_name
    ) as run:

        run_id = run.info.run_id

        print(f"MLflow Run ID: {run_id}")

        mlflow.set_tags({

            "project": "AutoValue AI",

            "role": role,

            "model_family": "MLP-F",

            "source_run": source["source_run"],

            "source_sha256": source["model_sha256"],

            "protocol": PROTOCOL,

            "registration_type": "bootstrap",

        })

        mlflow.log_params({

            "architecture": "128-64",

            "activation": "relu",

            "solver": "adam",

            "learning_rate": 0.0005,

            "epochs": 24,

            "batch_size": 128,

            "alpha": 0.001,

            "random_state": 42,

            "shuffle": True,

            "early_stopping": False,

            "training_start": source["start"],

            "training_end": source["end"],

            "training_rows": 100000,

            "validation_rows": len(X),

            "raw_features": len(MODEL),

            "target": "asking_price_rub",

            "currency": "RUB",

            "manifest_sha256": sha(
                DIR / "data_manifest.json"
            ),

        })

        metrics = {

            key: float(value)

            for key, value in source["metrics"].items()

        }

        metrics.update({

            f"EKB_{key}": float(value)

            for key, value in ekb_metrics.items()

        })

        mlflow.log_metrics(metrics)

        mlflow.log_dict(

            {

                "features": list(MODEL),

                "target": "asking_price_rub",

                "dtypes": {

                    column: str(dtype)

                    for column, dtype in X.dtypes.items()

                },

            },

            "metadata/schema.json",

        )

        packages = [

            "mlflow",

            "pycaret",

            "numpy",

            "pandas",

            "scikit-learn",

            "scipy",

            "polars",

            "pyarrow",

            "joblib",

            "lightgbm",

            "cloudpickle",

        ]

        versions = {

            name: version(name)

            for name in packages

        }

        mlflow.log_dict(

            versions,

            "metadata/versions.json",

        )

        mlflow.log_artifact(

            str(source["report_path"]),

            artifact_path="reports",

        )

        mlflow.log_artifact(

            str(ROOT / "requirements-mlflow.lock"),

            artifact_path="environment",

        )

        comparison_folder = (

            ROOT
            / "docs"
            / "reports"
            / "retraining"
            / RETRAINING_RUN

        )

        for filename in [

            "01_dashboard.png",

            "02_loss.png",

            "03_errors.png",

            "comparison.csv",

            "ekaterinburg.csv",

            "summary.json",

        ]:

            path = comparison_folder / filename

            if path.exists():

                mlflow.log_artifact(

                    str(path),

                    artifact_path="comparison",

                )

        pycaret_table = (

            ROOT
            / "docs"
            / "reports"
            / "pycaret"
            / BASELINE_RUN
            / "cv.csv"

        )

        mlflow.log_artifact(

            str(pycaret_table),

            artifact_path="pycaret",

        )

        print("Сохранение конвейера в MLflow...")

        signature = infer_signature(

            X.iloc[:1000].copy(),

            predictions[:1000],

        )

        requirements = [

            f"{name}=={value}"

            for name, value in versions.items()

        ]

        mlflow.sklearn.log_model(

            sk_model=model,

            artifact_path="model",

            signature=signature,

            pip_requirements=requirements,

            code_paths=[
                str(ROOT / "src")
            ],

        )

    return run_id


def verify_registry_model(
    model_uri,
    X,
    original_predictions,
):

    print(f"Загрузка из MLflow: {model_uri}")

    loaded = mlflow.sklearn.load_model(
        model_uri
    )

    experiment = RegressionExperiment()

    restored_predictions = forecast(

        experiment,

        loaded,

        X,

    )

    difference = verify_predictions(

        original_predictions,

        restored_predictions,

    )

    print(
        f"Максимальное расхождение: "
        f"{difference:.8f} ₽"
    )

    return difference


def register(
    client,
    role,
    keys,
    X,
    y,
    city_mask,
    verify_only=False,
):

    header(f"МОДЕЛЬ {role}")

    source = get_source(role)

    stage = expected_stage(role)

    predictions = read_predictions(
        source,
        keys,
        y,
    )

    ekb_metrics = score(

        y[city_mask],

        predictions[city_mask],

    )

    print(f"Период: {source['start']} — {source['end']}")

    print(
        f"MAE: "
        f"{source['metrics']['MAE']:,.0f} ₽"
    )

    print(
        f"Попадание ±15%: "
        f"{source['metrics']['HitRate_15']:.2f}%"
    )

    print(
        f"SHA-256: {source['model_sha256']}"
    )

    versions = existing_versions(client)

    existing = find_existing_version(

        versions,

        source["model_sha256"],

    )

    if existing is not None:

        print(
            f"Версия уже существует: "
            f"{existing.version}"
        )

        if (

            existing.tags.get("role") != role

            or existing.tags.get("project")
            != "AutoValue AI"

        ):

            raise ValueError(
                "Не совпадают метки зарегистрированной модели"
            )

        registered = existing

    else:

        if verify_only:

            raise RuntimeError(
                f"Модель {role} ещё не зарегистрирована"
            )

        if any(

            item.current_stage == stage

            for item in versions

        ):

            raise RuntimeError(
                f"Стадия {stage} уже занята другой моделью"
            )

        print("Загрузка исходной модели...")

        experiment = RegressionExperiment()

        model = experiment.load_model(

            str(
                source["model_path"].with_suffix("")
            ),

            verbose=False,

        )

        print("Проверка исходных прогнозов...")

        source_predictions = forecast(

            experiment,

            model,

            X,

        )

        verify_predictions(

            predictions,

            source_predictions,

        )

        run_id = log_source(

            source,

            model,

            X,

            predictions,

            ekb_metrics,

        )

        runs_uri = f"runs:/{run_id}/model"

        print("Проверка сохранённого артефакта...")

        verify_registry_model(

            runs_uri,

            X,

            predictions,

        )

        print("Регистрация версии...")

        registered = mlflow.register_model(

            model_uri=runs_uri,

            name=MODEL_NAME,

            await_registration_for=180,

            tags={

                "project": "AutoValue AI",

                "role": role,

                "source_sha256":
                    source["model_sha256"],

                "source_run":
                    source["source_run"],

                "protocol": PROTOCOL,

            },

        )

    version_number = str(
        registered.version
    )

    current = client.get_model_version(

        name=MODEL_NAME,

        version=version_number,

    )

    if current.status != "READY":

        raise RuntimeError(
            f"Версия не готова: {current.status}"
        )

    model_uri = (

        f"models:/{MODEL_NAME}/{version_number}"

    )

    difference = verify_registry_model(

        model_uri,

        X,

        predictions,

    )

    if current.current_stage == "None":

        if verify_only:

            raise RuntimeError(
                "Стадия модели ещё не назначена"
            )

        occupied = [

            item

            for item in existing_versions(client)

            if item.current_stage == stage

        ]

        if occupied:

            raise RuntimeError(
                f"Стадия {stage} уже занята"
            )

        print(
            f"Назначение стадии {stage}..."
        )

        client.transition_model_version_stage(

            name=MODEL_NAME,

            version=version_number,

            stage=stage,

            archive_existing_versions=False,

        )

    else:

        print(
            f"Сохраняем существующую стадию: "
            f"{current.current_stage}"
        )

    final = client.get_model_version(

        name=MODEL_NAME,

        version=version_number,

    )

    if final.current_stage != stage:

        raise RuntimeError(

            f"Версия {version_number} уже находится "
            f"в стадии {final.current_stage}. "
            "Автоматический возврат стадии запрещён."

        )

    print()
    print(f"Модель: {MODEL_NAME}")

    print(f"Версия: {version_number}")

    print(f"Стадия: {final.current_stage}")

    print(f"Run ID: {final.run_id}")

    print("Проверка успешно завершена.")

    return {

        "role": role,

        "registered_model": MODEL_NAME,

        "version": version_number,

        "stage": final.current_stage,

        "run_id": final.run_id,

        "source_run": source["source_run"],

        "source_sha256": source["model_sha256"],

        "model_uri": model_uri,

        "checked_rows": len(y),

        "max_reload_diff_rub": difference,

        "MAE": source["metrics"]["MAE"],

        "HitRate_15": source["metrics"]["HitRate_15"],

        "EKB_MAE": ekb_metrics["MAE"],

    }


def run(verify_only=False):

    header("AUTOVALUE AI — MLFLOW MODEL REGISTRY")

    print(f"Tracking URI: {TRACKING_URI}")

    print(f"Эксперимент: {EXPERIMENT_NAME}")

    print(f"Название модели: {MODEL_NAME}")

    print(f"Режим проверки: {verify_only}")

    client = connect()

    print("Соединение с MLflow установлено.")

    if not verify_only:

        mlflow.set_experiment(EXPERIMENT_NAME)

    print("\nЗагрузка валидационной выборки...")

    keys, X, y = validation()

    X = X.to_pandas()

    y = np.asarray(y).reshape(-1)

    if len(X) != 207195:

        raise ValueError(
            "Некорректный размер валидации"
        )

    if list(X.columns) != list(MODEL):

        raise ValueError(
            "Изменилась схема входных данных"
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
            "Нарушен порядок идентификаторов"
        )

    city_mask = (

        cities["city"] == "Екатеринбург"

    ).to_numpy()

    if city_mask.sum() != 6094:

        raise ValueError(
            "Изменился размер выборки Екатеринбурга"
        )

    results = {}

    with threadpool_limits(limits=1):

        for role in ["A", "B"]:

            results[role] = register(

                client,

                role,

                keys,

                X,

                y,

                city_mask,

                verify_only=verify_only,

            )

    if results["A"]["version"] == results["B"]["version"]:

        raise RuntimeError(
            "Версии моделей совпадают"
        )

    REPORT_DIR.mkdir(

        parents=True,

        exist_ok=True,

    )

    report = {

        "timestamp": datetime.now().isoformat(),

        "protocol": PROTOCOL,

        "tracking_uri": TRACKING_URI,

        "mlflow_version": mlflow.__version__,

        "experiment": EXPERIMENT_NAME,

        "verify_only": verify_only,

        "models": results,

    }

    filename = (

        "verification.json"

        if verify_only

        else "registration.json"

    )

    write_json(

        REPORT_DIR / filename,

        report,

    )

    header("ИТОГОВОЕ СОСТОЯНИЕ REGISTRY")

    for role, result in results.items():

        print(

            f"{role} | "

            f"Version {result['version']} | "

            f"{result['stage']} | "

            f"MAE {result['MAE']:,.0f} ₽"

        )

    print()

    print(f"MLflow: {TRACKING_URI}")

    print(f"Отчёт: {REPORT_DIR / filename}")

    header("ОПЕРАЦИЯ ЗАВЕРШЕНА")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--verify-only",

        action="store_true",

    )

    args = parser.parse_args()

    logging.basicConfig(

        level=logging.INFO,

        format="%(asctime)s %(levelname)s %(message)s",

    )

    try:

        run(
            verify_only=args.verify_only
        )

    except Exception:

        logging.exception(
            "Ошибка работы с MLflow Registry"
        )

        raise


if __name__ == "__main__":

    main()