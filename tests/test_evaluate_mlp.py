import numpy as np
import pandas as pd
import pytest

from src.evaluate_mlp import (
    add_price_groups,
    validate_predictions,
    validate_separation,
)


def test_valid_predictions():

    actual = np.array([100000, 200000, 300000])
    predicted = np.array([110000, 190000, 310000])

    validate_predictions(actual, predicted)


def test_invalid_prediction_nan():

    with pytest.raises(ValueError):

        validate_predictions(
            [100000, 200000],
            [100000, np.nan]
        )


def test_invalid_prediction_inf():

    with pytest.raises(ValueError):

        validate_predictions(
            [100000, 200000],
            [100000, np.inf]
        )


def test_invalid_actual_price():

    with pytest.raises(ValueError):

        validate_predictions(
            [100000, 0],
            [100000, 200000]
        )


def test_different_sizes():

    with pytest.raises(ValueError):

        validate_predictions(
            [100000, 200000],
            [100000]
        )


def test_empty_arrays():

    with pytest.raises(ValueError):

        validate_predictions([], [])


def test_non_positive_prediction_preserved():

    predicted = np.array([-10000, 0, 150000])

    validate_predictions(
        [100000, 200000, 300000],
        predicted
    )

    assert predicted[0] == -10000
    assert predicted[1] == 0


def test_separate_ids():

    validate_separation(
        [1, 2, 3],
        [4, 5, 6]
    )


def test_overlapping_ids():

    with pytest.raises(ValueError):

        validate_separation(
            [1, 2, 3],
            [3, 4, 5]
        )


def test_duplicate_ids():

    with pytest.raises(ValueError):

        validate_separation(
            [1, 1, 2],
            [3, 4, 5]
        )


def test_price_groups():

    data = pd.DataFrame({
        "actual_price": [
            100000,
            300000,
            400000,
            800000,
            1200000,
            1800000,
            2500000,
            4000000,
            7000000,
        ]
    })

    result = add_price_groups(data)

    assert len(result) == 9

    assert result["price_group"].isna().sum() == 0

    assert result.iloc[0]["price_group"] == "До 300 тыс."

    assert result.iloc[1]["price_group"] == "До 300 тыс."

    assert result.iloc[-1]["price_group"] == "Более 5 млн"