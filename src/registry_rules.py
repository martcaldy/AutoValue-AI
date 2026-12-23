"""
AutoValue AI.

Правила регистрации и проверки моделей.
"""

import numpy as np


MODEL_NAME = "car-price-rub"

EXPERIMENT_NAME = "AutoValue-AI"

TRACKING_URI = "http://127.0.0.1:5055"

MLFLOW_VERSION = "2.22.5"

PROTOCOL = "10.1.1"

PREDICTION_TOLERANCE = 0.01


def expected_stage(role):

    stages = {

        "A": "Production",

        "B": "Staging",

    }

    if role not in stages:

        raise ValueError(
            f"Неизвестная роль модели: {role}"
        )

    return stages[role]


def verify_predictions(
    original,
    restored,
):

    original = np.asarray(
        original,
        dtype=np.float64,
    )

    restored = np.asarray(
        restored,
        dtype=np.float64,
    )

    if (
        original.ndim != 1
        or restored.ndim != 1
        or original.shape != restored.shape
        or len(original) == 0
    ):

        raise ValueError(
            "Некорректные размеры прогнозов"
        )

    for values in [original, restored]:

        if not np.isfinite(values).all():

            raise ValueError(
                "Обнаружены некорректные прогнозы"
            )

        if (values <= 0).any():

            raise ValueError(
                "Обнаружены неположительные прогнозы"
            )

    difference = float(

        np.max(

            np.abs(
                original - restored
            )

        )

    )

    if difference > PREDICTION_TOLERANCE:

        raise ValueError(
            f"Расхождение прогнозов: {difference} ₽"
        )

    return difference


def find_existing_version(
    versions,
    source_sha256,
):

    matches = [

        version

        for version in versions

        if version.tags.get(
            "source_sha256"
        ) == source_sha256

    ]

    if len(matches) > 1:

        raise ValueError(
            "Обнаружены дублирующиеся версии модели"
        )

    if not matches:

        return None

    return matches[0]