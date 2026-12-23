"""
AutoValue AI.

Статистические методы обнаружения дрейфа данных.
"""

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp


# ============================================================
# 1. Параметры мониторинга
# ============================================================

PROTOCOL_VERSION = "9.1.2"

P_VALUE_THRESHOLD = 0.01

KS_THRESHOLD = 0.10

MILEAGE_SHIFT = 50000


NUMERIC_FEATURES = [
    "km",
    "vehicle_age",
    "power",
    "liters",
    "annual_mileage",
]


CATEGORICAL_FEATURES = [
    "brand",
    "region",
    "engine",
    "transmission",
    "drive",
    "body",
]


# ============================================================
# 2. Основное правило обнаружения дрейфа
# ============================================================

def detect_drift(
    statistic: float,
    p_value: float,
) -> bool:

    if not np.isfinite(statistic):
        raise ValueError("Некорректная статистика KS")

    if not np.isfinite(p_value):
        raise ValueError("Некорректное p-value")

    if not 0 <= statistic <= 1:
        raise ValueError("D должно находиться от 0 до 1")

    if not 0 <= p_value <= 1:
        raise ValueError("p-value должно находиться от 0 до 1")

    return bool(
        statistic >= KS_THRESHOLD
        and p_value < P_VALUE_THRESHOLD
    )


# ============================================================
# 3. Подготовка числовых данных
# ============================================================

def clean_numeric(values):

    array = pd.to_numeric(
        pd.Series(values),
        errors="raise",
    ).to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )

    finite = np.isfinite(array)

    missing = int((~finite).sum())

    cleaned = array[finite]

    if len(cleaned) == 0:

        raise ValueError(
            "Нет доступных числовых значений"
        )

    return cleaned, missing


# ============================================================
# 4. Тест Колмогорова–Смирнова
# ============================================================

def numeric_drift(reference, current):

    ref, ref_missing = clean_numeric(reference)

    cur, cur_missing = clean_numeric(current)

    result = ks_2samp(
        ref,
        cur,
        alternative="two-sided",
        method="asymp" if min(len(ref), len(cur)) > 10000 else "auto",
    )

    statistic = float(result.statistic)

    p_value = float(result.pvalue)

    return {

        "reference_count": len(ref),

        "current_count": len(cur),

        "reference_missing": ref_missing,

        "current_missing": cur_missing,

        "reference_mean": float(np.mean(ref)),

        "current_mean": float(np.mean(cur)),

        "reference_median": float(np.median(ref)),

        "current_median": float(np.median(cur)),

        "D": statistic,

        "p_value": p_value,

        "drift": detect_drift(
            statistic,
            p_value,
        ),
    }


# ============================================================
# 5. Анализ категориальных признаков
# ============================================================

def category_shares(values):

    data = pd.Series(
        values,
        dtype="string",
    )

    if len(data) == 0:

        raise ValueError(
            "Пустая категориальная выборка"
        )

    data = data.fillna("__MISSING__")

    return data.value_counts(
        normalize=True
    )


def categorical_drift(reference, current):

    ref = category_shares(reference)

    cur = category_shares(current)

    combined = pd.concat(
        [ref, cur],
        axis=1,
    ).fillna(0)

    combined.columns = [
        "reference_share",
        "current_share",
    ]

    difference = (

        combined["current_share"]

        - combined["reference_share"]

    )

    tvd = float(
        0.5 * difference.abs().sum()
    )

    return {

        "TVD": tvd,

        "reference_categories": len(ref),

        "current_categories": len(cur),

        "new_categories": len(
            set(cur.index) - set(ref.index)
        ),

        "disappeared_categories": len(
            set(ref.index) - set(cur.index)
        ),
    }


# ============================================================
# 6. Имитация дрейфа пробега
# ============================================================

def simulate_mileage_drift(
    data: pd.DataFrame,
    shift: float = MILEAGE_SHIFT,
):

    if not np.isfinite(shift) or shift <= 0:

        raise ValueError(
            "Сдвиг должен быть положительным"
        )

    result = data.copy(deep=True)

    result["km"] = (

        result["km"].astype(float)

        + shift

    )

    age = result["vehicle_age"]
    # Keep the same rule as src.features for vehicles under one year.
    result["annual_mileage"] = result["km"].where(
        result["km"] >= 0
    ) / age.where(age > 0)

    return result


# ============================================================
# 7. Проверка идентификаторов
# ============================================================

def validate_ids(reference_ids, current_ids):

    ref = pd.Index(reference_ids)

    cur = pd.Index(current_ids)

    if len(ref) == 0 or len(cur) == 0:

        raise ValueError("Пустая выборка ID")

    if ref.hasnans or cur.hasnans:

        raise ValueError("Обнаружены пропущенные ID")

    if not ref.is_unique or not cur.is_unique:

        raise ValueError("Повторяющиеся ID")

    if len(ref.intersection(cur)) > 0:

        raise ValueError(
            "Обнаружено пересечение выборок"
        )