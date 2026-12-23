"""
AutoValue AI.

Подготовка вложенных выборок для Learning Curves.
"""

from datetime import date
from pathlib import Path

import json

import polars as pl

from src.splits import (
    ROOT,
    DIR,
    FEATURES,
    MODEL,
    SEED,
    sha,
    subsets,
)


# ============================================================
# 1. Настройки
# ============================================================

SIZES = (
    5000,
    30000,
    100000,
    300000,
    500000,
)

ORIGINAL_SIZES = (
    5000,
    30000,
    100000,
)

CURVE_DIR = (
    ROOT
    / "data"
    / "processed"
    / "learning_curve"
)

MANIFEST = CURVE_DIR / "manifest.json"

ORIGINAL_MANIFEST = DIR / "data_manifest.json"


# ============================================================
# 2. Проверка идентификаторов
# ============================================================

def validate_keys(keys, expected_size):

    if len(keys) != expected_size:

        raise ValueError(
            "Неверный размер выборки"
        )

    if keys.columns != ["id", "date"]:

        raise ValueError(
            "Неверный состав столбцов"
        )

    if keys["id"].null_count() > 0:

        raise ValueError(
            "Обнаружены пустые ID"
        )

    if keys["date"].null_count() > 0:

        raise ValueError(
            "Обнаружены пустые даты"
        )

    if keys["id"].n_unique() != expected_size:

        raise ValueError(
            "Обнаружены повторяющиеся ID"
        )

    if (
        keys["date"].min() < date(2023, 1, 1)
        or keys["date"].max() > date(2023, 9, 30)
    ):

        raise ValueError(
            "Нарушены временные границы"
        )

    if not keys.equals(
        keys.sort("date", "id")
    ):

        raise ValueError(
            "Нарушен порядок строк"
        )


# ============================================================
# 3. Проверка вложенности
# ============================================================

def validate_nested(smaller, larger):

    missing = smaller.join(
        larger,
        on=["id", "date"],
        how="anti",
    )

    if len(missing) > 0:

        raise ValueError(
            "Нарушена вложенность выборок"
        )


# ============================================================
# 4. Чтение исходного манифеста
# ============================================================

def read_original_manifest():

    return json.loads(
        ORIGINAL_MANIFEST.read_text(
            encoding="utf-8"
        )
    )


def read_original_keys(name, manifest):

    path = DIR / f"{name}.parquet"

    info = manifest["files"][name]

    if sha(path) != info["sha256"]:

        raise ValueError(
            f"Изменился файл {name}"
        )

    keys = pl.read_parquet(path)

    validate_keys(
        keys,
        info["rows"]
    )

    return keys


# ============================================================
# 5. Формирование выборок
# ============================================================

def prepare_samples():

    if MANIFEST.exists():

        print(
            "Выборки уже сформированы."
        )

        verify_samples()

        return


    CURVE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    original = read_original_manifest()

    print("=" * 65)

    print("AUTOVALUE AI")

    print("Формирование расширенных выборок")

    print("=" * 65)

    print("\n[1/4] Проверка исходных данных...")

    expected_hash = original["inputs"][
        "data/processed/features.parquet"
    ]

    if sha(FEATURES) != expected_hash:

        raise ValueError(
            "Изменился файл признаков"
        )

    for filename in (
        "data/interim/normalized.parquet",
        "data/interim/suspicious.parquet",
        "src/splits.py",
    ):

        if sha(ROOT / filename) != original["inputs"][filename]:

            raise ValueError(
                f"Изменился файл {filename}"
            )

    parent = read_original_keys(
        "train_initial",
        original
    )

    print(
        f"Доступно автомобилей: {len(parent):,}"
    )

    if len(parent) < max(SIZES):

        raise ValueError(
            "Недостаточно обучающих данных"
        )


    print("\n[2/4] Загрузка марок и регионов...")

    source = (

        parent.lazy()

        .join(
            pl.scan_parquet(FEATURES)
            .select("id", "brand", "region"),
            on="id",
            how="inner",
            maintain_order="left",
        )

        .collect(engine="streaming")

    )

    if len(source) != len(parent):

        raise ValueError(
            "Ошибка получения признаков"
        )


    print("\n[3/4] Формирование выборок...")

    manifest = {

        "version": "8.3.1",

        "seed": SEED,

        "parent": "train_initial",

        "parent_rows": len(parent),

        "original_manifest_sha256": sha(
            ORIGINAL_MANIFEST
        ),

        "features_sha256": expected_hash,

        "sizes": list(SIZES),

        "files": {},

    }

    previous = None

    for keys in subsets(
        source,
        sizes=SIZES
    ):

        size = len(keys)

        print(
            f"\nВыборка {size:,} автомобилей"
        )

        validate_keys(keys, size)

        validate_nested(keys, parent)

        if previous is not None:

            validate_nested(
                previous,
                keys
            )

        if size in ORIGINAL_SIZES:

            original_keys = read_original_keys(
                f"train_initial_{size}",
                original
            )

            if not keys.equals(original_keys):

                raise ValueError(
                    f"Выборка {size} не совпадает "
                    "с первоначальной"
                )

            print(
                "Совпадение с исходной выборкой подтверждено"
            )

        path = CURVE_DIR / f"train_{size}.parquet"

        keys.write_parquet(
            path,
            compression="zstd"
        )

        manifest["files"][str(size)] = {

            "rows": size,

            "start": str(
                keys["date"].min()
            ),

            "end": str(
                keys["date"].max()
            ),

            "sha256": sha(path),

        }

        print(
            f"Начало: {keys['date'].min()}"
        )

        print(
            f"Конец: {keys['date'].max()}"
        )

        print("Вложенность подтверждена.")

        previous = keys


    MANIFEST.write_text(

        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2
        ),

        encoding="utf-8"

    )

    print("\n[4/4] Итоговая проверка...")

    verify_samples()


# ============================================================
# 6. Загрузка ключей
# ============================================================

def load_keys(size):

    if size not in SIZES:

        raise ValueError(
            f"Недопустимый размер: {size}"
        )

    manifest = json.loads(
        MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    if (
        sha(ORIGINAL_MANIFEST)
        != manifest["original_manifest_sha256"]
    ):

        raise ValueError(
            "Изменился исходный манифест"
        )

    path = CURVE_DIR / f"train_{size}.parquet"

    expected_hash = manifest["files"][
        str(size)
    ]["sha256"]

    if sha(path) != expected_hash:

        raise ValueError(
            f"Изменена выборка {size}"
        )

    keys = pl.read_parquet(path)

    validate_keys(keys, size)

    return keys


# ============================================================
# 7. Загрузка признаков
# ============================================================

def load_curve_features(size):

    keys = load_keys(size)

    original = read_original_manifest()

    if sha(FEATURES) != original["inputs"][
        "data/processed/features.parquet"
    ]:

        raise ValueError(
            "Изменился файл признаков"
        )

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

    X = data.select(*MODEL)

    return keys, X


# ============================================================
# 8. Итоговая проверка
# ============================================================

def verify_samples():

    previous = None

    original = read_original_manifest()

    parent = read_original_keys(
        "train_initial",
        original
    )

    for size in SIZES:

        keys = load_keys(size)

        validate_nested(keys, parent)

        if previous is not None:

            validate_nested(previous, keys)

        if size in ORIGINAL_SIZES:

            original_keys = read_original_keys(
                f"train_initial_{size}",
                original
            )

            if not keys.equals(original_keys):

                raise ValueError(
                    "Изменился состав подвыборки"
                )

        print(
            f"{size:>8,} автомобилей — OK"
        )

        previous = keys

    print("\nВсе выборки успешно проверены.")

    print(f"Каталог: {CURVE_DIR}")


if __name__ == "__main__":

    prepare_samples()