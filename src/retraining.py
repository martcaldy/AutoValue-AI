"""
AutoValue AI.

Подготовка эксперимента по переобучению нейросети.
"""

import json

from datetime import date

import numpy as np
import polars as pl

from src.splits import (
    ROOT,
    DIR,
    FEATURES,
    INPUT,
    MODEL,
    load_features,
    subsets,
    sha,
)

from src.temporal_analysis import (
    load_period_targets,
)


# ============================================================
# 1. Конфигурация исследования
# ============================================================

PROTOCOL = "9.2.1"

TRAIN_SIZE = 100000

BASELINE_RUN = "run_20261223_114036_706629"


WINDOWS = {

    "B1": (
        date(2024, 1, 1),
        date(2024, 12, 31),
    ),

    "B2": (
        date(2024, 7, 1),
        date(2024, 12, 31),
    ),

    "B3": (
        date(2024, 10, 1),
        date(2024, 12, 31),
    ),

}


# ============================================================
# 2. Контроль исходных файлов
# ============================================================

def verify_inputs():

    manifest = json.loads(
        (DIR / "data_manifest.json").read_text(
            encoding="utf-8"
        )
    )

    for path in [*INPUT, FEATURES]:

        key = path.relative_to(ROOT).as_posix()

        if sha(path) != manifest["inputs"][key]:

            raise ValueError(
                f"Контрольная сумма не совпадает: {key}"
            )

    for role in [
        "current",
        "current_100000",
        "validation",
    ]:

        path = DIR / f"{role}.parquet"

        if sha(path) != manifest["files"][role]["sha256"]:

            raise ValueError(
                f"Изменилась выборка {role}"
            )


# ============================================================
# 3. Проверка обучающих данных
# ============================================================

def validate_training_keys(
    keys,
    name,
    expected_size=TRAIN_SIZE,
):

    if name not in WINDOWS:

        raise ValueError(
            f"Неизвестная модель {name}"
        )

    if len(keys) != expected_size:

        raise ValueError(
            f"Ожидалось {expected_size} строк, "
            f"получено {len(keys)}"
        )

    if keys["id"].null_count() > 0:

        raise ValueError("Обнаружены пустые ID")

    if keys["date"].null_count() > 0:

        raise ValueError("Обнаружены пустые даты")

    if keys["id"].n_unique() != len(keys):

        raise ValueError("Обнаружены повторяющиеся ID")

    start, end = WINDOWS[name]

    if (
        keys["date"].min() < start
        or keys["date"].max() > end
    ):

        raise ValueError(
            "Нарушены временные границы"
        )

    if not keys.equals(
        keys.sort("date", "id")
    ):

        raise ValueError(
            "Нарушен хронологический порядок"
        )


# ============================================================
# 4. Проверка отсутствия пересечений
# ============================================================

def validate_separation(train_ids, validation_ids):

    if not set(train_ids).isdisjoint(
        validation_ids
    ):

        raise ValueError(
            "Обучение пересекается с валидацией"
        )


# ============================================================
# 5. Подготовка выборок
# ============================================================

def prepare_keys(name):

    if name not in WINDOWS:

        raise ValueError(
            f"Неизвестная модель {name}"
        )

    if name == "B1":

        keys = pl.read_parquet(
            DIR / "current_100000.parquet"
        )

    else:

        start, end = WINDOWS[name]

        source = (

            pl.scan_parquet(
                DIR / "current.parquet"
            )

            .filter(
                pl.col("date").is_between(
                    start,
                    end,
                )
            )

            .join(

                pl.scan_parquet(FEATURES)

                .select(
                    "id",
                    "brand",
                    "region",
                ),

                on="id",

                how="inner",

            )

            .collect(engine="streaming")

        )

        print(
            f"Доступно автомобилей: "
            f"{len(source):,}"
        )

        if len(source) < TRAIN_SIZE:

            raise ValueError(
                "Недостаточно автомобилей "
                "для обучающей выборки"
            )

        # Используем тот же алгоритм отбора,
        # что и на предыдущих этапах проекта.

        samples = subsets(
            source,
            sizes=(
                5000,
                30000,
                TRAIN_SIZE,
            ),
        )

        for sample in samples:

            keys = sample

    keys = keys.sort("date", "id")

    validate_training_keys(keys, name)

    return keys


# ============================================================
# 6. Получение характеристик автомобилей
# ============================================================

def prepare_training_data(name):

    keys = prepare_keys(name)

    data = (

        keys.lazy()

        .join(

            pl.scan_parquet(FEATURES)

            .select("id", *MODEL),

            on="id",

            how="inner",

            maintain_order="left",

        )

        .collect(engine="streaming")

    )

    if not keys["id"].equals(data["id"]):

        raise ValueError(
            "Нарушен порядок автомобилей"
        )

    features = data.select(*MODEL)

    target = load_period_targets(
        keys,
        "current",
    )

    target = np.asarray(
        target,
        dtype=np.float64,
    ).reshape(-1)

    if len(target) != TRAIN_SIZE:

        raise ValueError(
            "Некорректное количество цен"
        )

    if not np.isfinite(target).all():

        raise ValueError(
            "Обнаружены некорректные цены"
        )

    if (target <= 0).any():

        raise ValueError(
            "Обнаружены неположительные цены"
        )

    return keys, features, target


# ============================================================
# 7. Расчёт улучшения модели
# ============================================================

def improvement(
    baseline_mae,
    candidate_mae,
):

    if (
        not np.isfinite(baseline_mae)
        or baseline_mae <= 0
        or not np.isfinite(candidate_mae)
        or candidate_mae < 0
    ):

        raise ValueError(
            "Некорректные значения MAE"
        )

    return float(

        (

            baseline_mae

            - candidate_mae

        )

        / baseline_mae

        * 100

    )


# ============================================================
# 8. Выбор лучшей модели
# ============================================================

def select_winner(results):

    candidates = []

    for name, metrics in results.items():

        mae = metrics["MAE"]

        if (

            np.isfinite(mae)

            and mae >= 0

            and metrics["NonPositiveCount"] == 0

        ):

            candidates.append(
                (mae, name)
            )

    if not candidates:

        raise ValueError(
            "Нет допустимых моделей"
        )

    return min(candidates)[1]