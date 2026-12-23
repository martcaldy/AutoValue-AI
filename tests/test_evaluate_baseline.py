"""Тесты расчёта метрик качества регрессии."""

import numpy as np
import pytest

from src.evaluate_baseline import calculate_metrics


def test_perfect_predictions():
    """Идеальный прогноз."""

    actual = np.array([100, 200, 300])

    predicted = np.array([100, 200, 300])

    metrics = calculate_metrics(actual, predicted)

    assert metrics["MAE"] == 0
    assert metrics["RMSE"] == 0
    assert metrics["R2"] == 1
    assert metrics["MedAPE"] == 0

    assert metrics["HitRate_10"] == 100
    assert metrics["HitRate_15"] == 100
    assert metrics["HitRate_20"] == 100

    assert metrics["NonPositiveRate"] == 0


def test_mae():
    """Проверяем среднюю абсолютную ошибку."""

    actual = np.array([100, 200, 300])

    predicted = np.array([110, 180, 330])

    metrics = calculate_metrics(actual, predicted)

    assert metrics["MAE"] == pytest.approx(20)


def test_hit_rate():
    """Проверяем попадание в диапазон ±15%."""

    actual = np.array([100, 100, 100, 100, 100])

    predicted = np.array([95, 110, 85, 120, 70])

    metrics = calculate_metrics(actual, predicted)

    assert metrics["HitRate_15"] == pytest.approx(60)


def test_non_positive_predictions():
    """Проверяем обнаружение отрицательных прогнозов."""

    actual = np.array([100, 200, 300, 400])

    predicted = np.array([-50, 0, 300, 400])

    metrics = calculate_metrics(actual, predicted)

    assert metrics["NonPositiveRate"] == pytest.approx(50)


def test_medape():

    actual = np.array([100, 200, 300])

    predicted = np.array([110, 220, 330])

    metrics = calculate_metrics(actual, predicted)

    assert metrics["MedAPE"] == pytest.approx(10)


def test_negative_actual_price():

    actual = np.array([100, -200, 300])

    predicted = np.array([100, 200, 300])

    with pytest.raises(ValueError):
        calculate_metrics(actual, predicted)


def test_zero_actual_price():

    actual = np.array([100, 0, 300])

    predicted = np.array([100, 200, 300])

    with pytest.raises(ValueError):
        calculate_metrics(actual, predicted)


def test_different_lengths():

    actual = np.array([100, 200, 300])

    predicted = np.array([100, 200])

    with pytest.raises(ValueError):
        calculate_metrics(actual, predicted)


def test_nan_predictions():

    actual = np.array([100, 200, 300])

    predicted = np.array([100, np.nan, 300])

    with pytest.raises(ValueError):
        calculate_metrics(actual, predicted)


def test_empty_arrays():

    with pytest.raises(ValueError):
        calculate_metrics([], [])


def test_rmse():

    actual = np.array([100, 200])

    predicted = np.array([103, 204])

    metrics = calculate_metrics(actual, predicted)

    assert metrics["RMSE"] == pytest.approx(
        np.sqrt((3**2 + 4**2) / 2)
    )