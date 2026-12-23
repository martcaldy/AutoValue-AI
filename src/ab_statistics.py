"""
AutoValue AI.

Предварительное статистическое планирование
экспериментов для сравнения двух независимых долей.
"""

import math

from numbers import Integral, Real

import numpy as np

from scipy.stats import norm


# ============================================================
# 1. Проверка параметров
# ============================================================

def validate_probability(
    value,
    name,
):

    if (

        isinstance(value, bool)

        or not isinstance(value, Real)

        or not math.isfinite(value)

        or not 0 < value < 1

    ):

        raise ValueError(
            f"{name} должно находиться между 0 и 1"
        )


def validate_positive_integer(
    value,
    name,
):

    if (

        isinstance(value, bool)

        or not isinstance(value, Integral)

        or value <= 0

    ):

        raise ValueError(
            f"{name} должно быть положительным целым числом"
        )


def validate_parameters(
    mde,
    alpha,
    power,
):

    validate_probability(mde, "MDE")

    validate_probability(alpha, "Alpha")

    validate_probability(power, "Power")

    if power <= 0.5:

        raise ValueError(
            "Мощность должна превышать 0.5"
        )


# ============================================================
# 2. Консервативная оценка размера выборки
# ============================================================

def conservative_sample_size(
    mde,
    alpha=0.05,
    power=0.80,
):

    validate_parameters(
        mde,
        alpha,
        power,
    )

    # Критическое значение для двустороннего теста.

    z_alpha = norm.ppf(
        1 - alpha / 2
    )

    # Квантиль требуемой мощности.

    z_power = norm.ppf(
        power
    )

    # Максимальная дисперсия бинарного результата.

    max_variance = 0.25

    n = (

        2

        * max_variance

        * (z_alpha + z_power) ** 2

        / mde ** 2

    )

    return math.ceil(n)


# ============================================================
# 3. Размер выборки с учётом исходной успешности
# ============================================================

def baseline_sample_size(
    baseline,
    mde,
    alpha=0.05,
    power=0.80,
):

    validate_parameters(
        mde,
        alpha,
        power,
    )

    validate_probability(
        baseline,
        "Baseline",
    )

    p_a = baseline

    p_b = baseline + mde

    if p_b >= 1:

        raise ValueError(
            "Планируемый эффект недостижим "
            "для выбранного приближения"
        )

    p_mean = (
        p_a + p_b
    ) / 2

    z_alpha = norm.ppf(
        1 - alpha / 2
    )

    z_power = norm.ppf(
        power
    )

    null_variance = (

        2

        * p_mean

        * (1 - p_mean)

    )

    alternative_variance = (

        p_a * (1 - p_a)

        + p_b * (1 - p_b)

    )

    numerator = (

        z_alpha * math.sqrt(null_variance)

        + z_power * math.sqrt(alternative_variance)

    ) ** 2

    denominator = mde ** 2

    n = numerator / denominator

    return math.ceil(n)


# ============================================================
# 4. Продолжительность эксперимента
# ============================================================

def experiment_duration(
    total_sample,
    daily_traffic,
):

    validate_positive_integer(
        total_sample,
        "Размер выборки",
    )

    validate_positive_integer(
        daily_traffic,
        "Суточный трафик",
    )

    return math.ceil(
        total_sample / daily_traffic
    )


# ============================================================
# 5. Приближённая статистическая мощность
# ============================================================

def estimate_power(
    baseline,
    mde,
    n_per_group,
    alpha=0.05,
):

    validate_probability(
        baseline,
        "Baseline",
    )

    validate_probability(mde, "MDE")

    validate_probability(alpha, "Alpha")

    validate_positive_integer(
        n_per_group,
        "Размер группы",
    )

    p_a = baseline

    p_b = baseline + mde

    if p_b >= 1:

        raise ValueError(
            "Недопустимое ожидаемое значение"
        )

    p_mean = (
        p_a + p_b
    ) / 2

    z_alpha = norm.ppf(
        1 - alpha / 2
    )

    standard_error_null = math.sqrt(

        2

        * p_mean

        * (1 - p_mean)

        / n_per_group

    )

    standard_error_alt = math.sqrt(

        (

            p_a * (1 - p_a)

            + p_b * (1 - p_b)

        )

        / n_per_group

    )

    critical = (

        z_alpha

        * standard_error_null

    )

    upper_tail = norm.sf(

        (critical - mde)

        / standard_error_alt

    )

    lower_tail = norm.cdf(

        (-critical - mde)

        / standard_error_alt

    )

    return float(
        upper_tail + lower_tail
    )


# ============================================================
# 6. Мощность при максимальной дисперсии
# ============================================================

def conservative_power(
    n_per_group,
    mde,
    alpha=0.05,
):

    validate_probability(mde, "MDE")

    validate_probability(alpha, "Alpha")

    validate_positive_integer(
        n_per_group,
        "Размер группы",
    )

    z_alpha = norm.ppf(
        1 - alpha / 2
    )

    standard_error = math.sqrt(
        0.5 / n_per_group
    )

    effect = (

        mde

        / standard_error

    )

    upper_tail = norm.sf(
        z_alpha - effect
    )

    lower_tail = norm.cdf(
        -z_alpha - effect
    )

    return float(
        upper_tail + lower_tail
    )


# ============================================================
# 7. Расчёт основной бизнес-метрики
# ============================================================

def calculate_hit_rate(
    actual,
    predicted,
    tolerance=0.15,
):

    validate_probability(
        tolerance,
        "Допустимая ошибка",
    )

    actual = np.asarray(
        actual,
        dtype=np.float64,
    )

    predicted = np.asarray(
        predicted,
        dtype=np.float64,
    )

    if (

        actual.ndim != 1

        or predicted.ndim != 1

        or actual.shape != predicted.shape

        or len(actual) == 0

    ):

        raise ValueError(
            "Некорректные размеры массивов"
        )

    if (

        not np.isfinite(actual).all()

        or not np.isfinite(predicted).all()

    ):

        raise ValueError(
            "Обнаружены некорректные значения"
        )

    if (

        (actual <= 0).any()

        or (predicted <= 0).any()

    ):

        raise ValueError(
            "Цены должны быть положительными"
        )

    absolute_error = np.abs(
        predicted - actual
    )

    success = (

        absolute_error

        <= tolerance * actual

    )

    return float(
        success.mean()
    )