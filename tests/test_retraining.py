"""
Проверки эксперимента по переобучению MLP-F.
"""

from datetime import date

import numpy as np
import polars as pl
import pytest

from src.retraining import (
    WINDOWS,
    TRAIN_SIZE,
    validate_training_keys,
    validate_separation,
    improvement,
    select_winner,
)


def test_training_size():

    assert TRAIN_SIZE == 100000


def test_windows():

    assert WINDOWS["B1"] == (
        date(2024, 1, 1),
        date(2024, 12, 31),
    )

    assert WINDOWS["B2"] == (
        date(2024, 7, 1),
        date(2024, 12, 31),
    )

    assert WINDOWS["B3"] == (
        date(2024, 10, 1),
        date(2024, 12, 31),
    )


def test_valid_training_keys():

    keys = pl.DataFrame({
        "id": [1, 2, 3],
        "date": [
            date(2024, 10, 1),
            date(2024, 11, 1),
            date(2024, 12, 1),
        ],
    })

    validate_training_keys(
        keys,
        "B3",
        expected_size=3,
    )


def test_wrong_size():

    keys = pl.DataFrame({
        "id": [1, 2],
        "date": [
            date(2024, 10, 1),
            date(2024, 11, 1),
        ],
    })

    with pytest.raises(ValueError):

        validate_training_keys(
            keys,
            "B3",
            expected_size=3,
        )


def test_invalid_period():

    keys = pl.DataFrame({
        "id": [1, 2],
        "date": [
            date(2024, 1, 1),
            date(2024, 12, 1),
        ],
    })

    with pytest.raises(ValueError):

        validate_training_keys(
            keys,
            "B3",
            expected_size=2,
        )


def test_duplicate_ids():

    keys = pl.DataFrame({
        "id": [1, 1],
        "date": [
            date(2024, 10, 1),
            date(2024, 11, 1),
        ],
    })

    with pytest.raises(ValueError):

        validate_training_keys(
            keys,
            "B3",
            expected_size=2,
        )


def test_unknown_model():

    keys = pl.DataFrame({
        "id": [1],
        "date": [date(2024, 10, 1)],
    })

    with pytest.raises(ValueError):

        validate_training_keys(
            keys,
            "B4",
            expected_size=1,
        )


def test_overlap():

    with pytest.raises(ValueError):

        validate_separation(
            [1, 2, 3],
            [3, 4, 5],
        )


def test_no_overlap():

    validate_separation(
        [1, 2, 3],
        [4, 5, 6],
    )


def test_improvement():

    assert improvement(
        300000,
        200000,
    ) == pytest.approx(33.33333333)


def test_worse_model():

    assert improvement(
        100000,
        120000,
    ) == pytest.approx(-20)


def test_zero_baseline():

    with pytest.raises(ValueError):

        improvement(0, 100)


def test_select_winner():

    results = {

        "A": {
            "MAE": 300000,
            "NonPositiveCount": 0,
        },

        "B1": {
            "MAE": 200000,
            "NonPositiveCount": 0,
        },

        "B2": {
            "MAE": 150000,
            "NonPositiveCount": 0,
        },

    }

    assert select_winner(results) == "B2"


def test_invalid_predictions():

    results = {

        "A": {
            "MAE": 300000,
            "NonPositiveCount": 0,
        },

        "B1": {
            "MAE": 100000,
            "NonPositiveCount": 5,
        },

        "B2": {
            "MAE": np.nan,
            "NonPositiveCount": 0,
        },

    }

    assert select_winner(results) == "A"


def test_no_valid_models():

    with pytest.raises(ValueError):

        select_winner({

            "A": {
                "MAE": np.inf,
                "NonPositiveCount": 0,
            },

        })