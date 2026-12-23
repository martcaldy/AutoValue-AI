"""
AutoValue AI.

Проверки эксперимента Learning Curves.
"""

from datetime import date

import polars as pl
import pytest

from src.learning_curve_data import (
    SIZES,
    validate_keys,
    validate_nested,
)


def make_keys(ids):

    return pl.DataFrame({

        "id": ids,

        "date": [
            date(2023, 5, 1)
            for _ in ids
        ],

    })


def test_experiment_sizes():

    assert SIZES == (
        5000,
        30000,
        100000,
        300000,
        500000,
    )


def test_valid_keys():

    keys = make_keys([1, 2, 3])

    validate_keys(keys, 3)


def test_invalid_size():

    keys = make_keys([1, 2, 3])

    with pytest.raises(ValueError):

        validate_keys(keys, 4)


def test_duplicate_ids():

    keys = make_keys([1, 1, 2])

    with pytest.raises(ValueError):

        validate_keys(keys, 3)


def test_missing_id():

    keys = make_keys([1, None, 3])

    with pytest.raises(ValueError):

        validate_keys(keys, 3)


def test_invalid_date():

    keys = make_keys([1, 2, 3])

    keys = keys.with_columns(
        pl.lit(date(2025, 1, 1)).alias("date")
    )

    with pytest.raises(ValueError):

        validate_keys(keys, 3)


def test_nested_samples():

    first = make_keys([1, 2, 3])

    second = make_keys([1, 2, 3, 4, 5])

    validate_nested(first, second)


def test_not_nested_samples():

    first = make_keys([1, 2, 3])

    second = make_keys([2, 3, 4, 5])

    with pytest.raises(ValueError):

        validate_nested(first, second)


def test_nested_date_mismatch():

    first = make_keys([1, 2])

    second = make_keys([1, 2, 3])

    second = second.with_columns(
        pl.lit(date(2023, 6, 1)).alias("date")
    )

    with pytest.raises(ValueError):

        validate_nested(first, second)