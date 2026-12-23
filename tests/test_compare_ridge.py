"""Тесты сравнения Ridge и Ridge Log."""

import numpy as np
import pandas as pd
import pytest

from src.compare_ridge import (
    calculate_bias,
    compare_metrics,
    verify_same_cars,
)


def test_logarithm_roundtrip():
    """Проверка обратимости преобразования."""

    prices = np.array([
        50000,
        500000,
        1000000,
        5000000,
        20000000
    ])

    transformed = np.log1p(prices)

    restored = np.expm1(transformed)

    np.testing.assert_allclose(
        prices,
        restored
    )


def test_logarithm_relative_error():
    """Одинаковые относительные ошибки."""

    actual = np.array([
        500000,
        5000000
    ])

    predicted = np.array([
        400000,
        4000000
    ])

    errors = np.abs(
        np.log1p(actual) - np.log1p(predicted)
    )

    assert errors[0] == pytest.approx(
        errors[1],
        rel=0.0001
    )


def test_zero_bias():

    actual = np.array([100, 200, 300])

    predicted = np.array([100, 200, 300])

    assert calculate_bias(actual, predicted) == 0


def test_negative_bias():

    actual = np.array([100, 200, 300])

    predicted = np.array([90, 190, 290])

    assert calculate_bias(actual, predicted) == -10


def test_positive_bias():

    actual = np.array([100, 200, 300])

    predicted = np.array([110, 210, 310])

    assert calculate_bias(actual, predicted) == 10


def test_metrics_comparison():

    baseline = {
        "MAE": 100000,
        "HitRate_15": 20.0
    }

    logarithmic = {
        "MAE": 80000,
        "HitRate_15": 35.0
    }

    result = compare_metrics(
        baseline,
        logarithmic
    )

    assert len(result) == 2

    mae_row = result.loc[
        result["metric"] == "MAE"
    ].iloc[0]

    assert mae_row["difference"] == -20000

    hit_row = result.loc[
        result["metric"] == "HitRate_15"
    ].iloc[0]

    assert hit_row["difference"] == 15


def test_same_cars():

    first = pd.DataFrame({
        "id": [1, 2, 3],
        "actual_price": [100, 200, 300]
    })

    second = first.copy()

    verify_same_cars(first, second)


def test_different_cars():

    first = pd.DataFrame({
        "id": [1, 2, 3],
        "actual_price": [100, 200, 300]
    })

    second = pd.DataFrame({
        "id": [1, 2, 4],
        "actual_price": [100, 200, 300]
    })

    with pytest.raises(ValueError):
        verify_same_cars(first, second)


def test_different_prices():

    first = pd.DataFrame({
        "id": [1, 2],
        "actual_price": [100, 200]
    })

    second = pd.DataFrame({
        "id": [1, 2],
        "actual_price": [100, 300]
    })

    with pytest.raises(ValueError):
        verify_same_cars(first, second)


def test_duplicate_ids():

    first = pd.DataFrame({
        "id": [1, 1],
        "actual_price": [100, 200]
    })

    with pytest.raises(ValueError):
        verify_same_cars(first, first)