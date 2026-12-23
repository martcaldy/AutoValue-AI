from datetime import date

import numpy as np
import polars as pl
import pytest

from src.temporal_analysis import (
    calculate_temporal_metrics,
    validate_period,
    monthly_metrics,
)


def test_perfect_predictions():

    actual = np.array([100000, 200000, 300000])
    predicted = actual.copy()

    result = calculate_temporal_metrics(
        actual,
        predicted
    )

    assert result["MAE"] == 0
    assert result["Bias"] == 0
    assert result["HitRate_15"] == 100
    assert result["UnderpredictionRate"] == 0
    assert result["Count"] == 3


def test_underprediction():

    actual = np.array([100000, 200000])
    predicted = np.array([80000, 180000])

    result = calculate_temporal_metrics(
        actual,
        predicted
    )

    assert result["Bias"] == -20000
    assert result["UnderpredictionRate"] == 100
    assert result["MAE"] == 20000


def test_overprediction():

    actual = np.array([100000, 200000])
    predicted = np.array([120000, 220000])

    result = calculate_temporal_metrics(
        actual,
        predicted
    )

    assert result["Bias"] == 20000
    assert result["UnderpredictionRate"] == 0


def test_negative_predictions():

    actual = np.array([100000, 200000])
    predicted = np.array([-10000, 200000])

    result = calculate_temporal_metrics(
        actual,
        predicted
    )

    assert result["NonPositiveRate"] == 50


def test_invalid_price():

    with pytest.raises(ValueError):

        calculate_temporal_metrics(
            [100000, 0],
            [100000, 200000]
        )


def test_invalid_prediction():

    with pytest.raises(ValueError):

        calculate_temporal_metrics(
            [100000, 200000],
            [100000, np.nan]
        )


def test_valid_control_period():

    keys = pl.DataFrame({
        "id": [1, 2],
        "date": [
            date(2023, 10, 1),
            date(2023, 12, 31)
        ]
    })

    validate_period(keys, "control")


def test_invalid_control_period():

    keys = pl.DataFrame({
        "id": [1],
        "date": [date(2024, 1, 1)]
    })

    with pytest.raises(ValueError):
        validate_period(keys, "control")


def test_ab_test_forbidden():

    keys = pl.DataFrame({
        "id": [1],
        "date": [date(2025, 5, 1)]
    })

    with pytest.raises(ValueError):
        validate_period(keys, "ab_test")


def test_monthly_grouping():

    dates = pl.Series([
        date(2024, 1, 1),
        date(2024, 1, 15),
        date(2024, 2, 1),
        date(2024, 2, 15)
    ])

    actual = np.array([100, 200, 300, 400])
    predicted = np.array([100, 200, 200, 300])

    result = monthly_metrics(
        dates,
        actual,
        predicted,
        "Ridge",
        "current"
    )

    assert len(result) == 2

    assert result[0]["Month"] == "2024-01"
    assert result[0]["MAE"] == 0

    assert result[1]["Month"] == "2024-02"
    assert result[1]["MAE"] == 100

    assert sum(row["Count"] for row in result) == 4