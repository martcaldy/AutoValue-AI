"""Тесты подготовки данных для обучения Ridge."""

import numpy as np
import polars as pl
import pytest

from src.train_baseline import align_targets


def test_correct_target_order():
    """Проверяем восстановление правильного порядка цен."""

    keys = pl.DataFrame({
        "id": [3, 1, 2]
    })

    targets = pl.DataFrame({
        "id": [1, 2, 3],
        "price": [100000, 200000, 300000]
    })

    result = align_targets(keys, targets)

    expected = np.array([
        300000,
        100000,
        200000
    ])

    np.testing.assert_array_equal(result, expected)


def test_missing_target():
    """Отсутствующая цена должна вызвать ошибку."""

    keys = pl.DataFrame({
        "id": [1, 2, 3]
    })

    targets = pl.DataFrame({
        "id": [1, 2],
        "price": [100000, 200000]
    })

    with pytest.raises(ValueError):
        align_targets(keys, targets)


def test_duplicate_target():
    """Повторяющийся ID в таблице цен недопустим."""

    keys = pl.DataFrame({
        "id": [1, 2]
    })

    targets = pl.DataFrame({
        "id": [1, 1, 2],
        "price": [100000, 150000, 200000]
    })

    with pytest.raises(ValueError):
        align_targets(keys, targets)


def test_duplicate_training_id():
    """Повторяющийся ID в выборке недопустим."""

    keys = pl.DataFrame({
        "id": [1, 1]
    })

    targets = pl.DataFrame({
        "id": [1],
        "price": [100000]
    })

    with pytest.raises(ValueError):
        align_targets(keys, targets)


@pytest.mark.parametrize(
    "invalid_price",
    [-100.0, 0.0, np.nan, np.inf, -np.inf, None]
)
def test_invalid_price(invalid_price):
    """Проверяем некорректные цены."""

    keys = pl.DataFrame({
        "id": [1, 2]
    })

    targets = pl.DataFrame({
        "id": [1, 2],
        "price": [100000.0, invalid_price]
    })

    with pytest.raises(ValueError):
        align_targets(keys, targets)