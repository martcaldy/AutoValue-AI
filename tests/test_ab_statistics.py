"""
AutoValue AI.

Тестирование статистического планирования A/B-теста.
"""

import numpy as np
import pytest

from src.ab_statistics import (
    conservative_sample_size,
    baseline_sample_size,
    experiment_duration,
    estimate_power,
    conservative_power,
    calculate_hit_rate,
)


# ============================================================
# 1. Размер выборки
# ============================================================

def test_conservative_sample_size():

    result = conservative_sample_size(
        mde=0.05,
        alpha=0.05,
        power=0.80,
    )

    assert result == 1570


def test_weaker_effect_requires_more_data():

    small_effect = conservative_sample_size(
        mde=0.02
    )

    large_effect = conservative_sample_size(
        mde=0.05
    )

    assert small_effect > large_effect


def test_more_power_requires_more_data():

    normal = conservative_sample_size(
        mde=0.05,
        power=0.80,
    )

    high = conservative_sample_size(
        mde=0.05,
        power=0.90,
    )

    assert high > normal


def test_lower_alpha_requires_more_data():

    normal = conservative_sample_size(
        mde=0.05,
        alpha=0.05,
    )

    strict = conservative_sample_size(
        mde=0.05,
        alpha=0.01,
    )

    assert strict > normal


def test_baseline_sample_size():

    result = baseline_sample_size(
        baseline=0.13,
        mde=0.05,
    )

    assert 800 < result < 900


def test_conservative_bound():

    calculated = baseline_sample_size(
        baseline=0.13,
        mde=0.05,
    )

    conservative = conservative_sample_size(
        mde=0.05,
    )

    assert calculated <= conservative


# ============================================================
# 2. Проверка входных параметров
# ============================================================

@pytest.mark.parametrize(
    "mde",
    [0, -0.05, 1, 1.5, np.nan],
)
def test_invalid_mde(mde):

    with pytest.raises(ValueError):

        conservative_sample_size(
            mde=mde,
        )


@pytest.mark.parametrize(
    "alpha",
    [0, -0.1, 1, 2, np.nan],
)
def test_invalid_alpha(alpha):

    with pytest.raises(ValueError):

        conservative_sample_size(
            mde=0.05,
            alpha=alpha,
        )


@pytest.mark.parametrize(
    "power",
    [0, 0.5, -0.5, 1, 2, np.nan],
)
def test_invalid_power(power):

    with pytest.raises(ValueError):

        conservative_sample_size(
            mde=0.05,
            power=power,
        )


def test_impossible_effect():

    with pytest.raises(ValueError):

        baseline_sample_size(
            baseline=0.98,
            mde=0.05,
        )


# ============================================================
# 3. Продолжительность эксперимента
# ============================================================

def test_duration():

    assert experiment_duration(
        total_sample=3200,
        daily_traffic=400,
    ) == 8


def test_duration_rounding():

    assert experiment_duration(
        total_sample=3201,
        daily_traffic=400,
    ) == 9


def test_zero_traffic():

    with pytest.raises(ValueError):

        experiment_duration(
            total_sample=3200,
            daily_traffic=0,
        )


def test_negative_sample():

    with pytest.raises(ValueError):

        experiment_duration(
            total_sample=-100,
            daily_traffic=400,
        )


# ============================================================
# 4. Статистическая мощность
# ============================================================

def test_power_at_planned_size():

    result = conservative_power(
        n_per_group=1600,
        mde=0.05,
    )

    assert result >= 0.80


def test_power_increases_with_sample():

    small = estimate_power(
        baseline=0.13,
        mde=0.05,
        n_per_group=500,
    )

    large = estimate_power(
        baseline=0.13,
        mde=0.05,
        n_per_group=1600,
    )

    assert large > small


def test_power_range():

    result = estimate_power(
        baseline=0.13,
        mde=0.05,
        n_per_group=1600,
    )

    assert 0 <= result <= 1


def test_zero_sample_for_power():

    with pytest.raises(ValueError):

        conservative_power(
            n_per_group=0,
            mde=0.05,
        )


# ============================================================
# 5. Бизнес-метрика
# ============================================================

def test_hit_rate():

    actual = [100, 100, 100, 100]

    predicted = [100, 110, 120, 200]

    result = calculate_hit_rate(
        actual,
        predicted,
    )

    assert result == pytest.approx(0.5)


def test_hit_rate_boundary():

    result = calculate_hit_rate(
        [100, 100],
        [85, 115],
    )

    assert result == pytest.approx(1.0)


def test_zero_price():

    with pytest.raises(ValueError):

        calculate_hit_rate(
            [0, 100],
            [100, 100],
        )


def test_prediction_length():

    with pytest.raises(ValueError):

        calculate_hit_rate(
            [100, 200],
            [100],
        )


def test_empty_predictions():

    with pytest.raises(ValueError):

        calculate_hit_rate([], [])