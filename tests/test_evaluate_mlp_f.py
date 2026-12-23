import numpy as np
import pandas as pd
import pytest

from src.evaluate_mlp_f import (
    align_previous_predictions,
    compare_predictions,
)


def sample():

    return pd.DataFrame({

        "id": [1, 2, 3],

        "actual_price": [
            100000,
            200000,
            300000
        ],

        "predicted_price": [
            50000,
            180000,
            300000
        ],

    })


def test_alignment():

    previous = sample()

    current = previous.iloc[::-1].reset_index(
        drop=True
    )

    result = align_previous_predictions(
        previous,
        current
    )

    np.testing.assert_array_equal(
        result["id"],
        current["id"]
    )


def test_different_ids():

    previous = sample()

    current = sample()

    current.loc[0, "id"] = 999

    with pytest.raises(ValueError):

        align_previous_predictions(
            previous,
            current
        )


def test_duplicate_ids():

    previous = sample()

    current = sample()

    current.loc[0, "id"] = 2

    with pytest.raises(ValueError):

        align_previous_predictions(
            previous,
            current
        )


def test_price_mismatch():

    previous = sample()

    current = sample()

    current.loc[0, "actual_price"] = 500000

    with pytest.raises(AssertionError):

        align_previous_predictions(
            previous,
            current
        )


def test_all_predictions_improve():

    previous = sample()

    current = sample()

    current["predicted_price"] = (
        current["actual_price"]
    )

    result = compare_predictions(
        previous,
        current
    )

    assert result["improved"] == 2

    assert result["unchanged"] == 1

    assert result["worsened"] == 0

    assert result["new_only_hit"] == 1


def test_identical_predictions():

    previous = sample()

    current = sample()

    result = compare_predictions(
        previous,
        current
    )

    assert result["improved"] == 0

    assert result["worsened"] == 0

    assert result["unchanged"] == 3

    assert result["new_only_hit"] == 0

    assert result["old_only_hit"] == 0