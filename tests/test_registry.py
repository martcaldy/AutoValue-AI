"""
Проверка правил регистрации моделей AutoValue AI.
"""

import numpy as np
import pytest

from src.registry_rules import (
    MODEL_NAME,
    EXPERIMENT_NAME,
    TRACKING_URI,
    expected_stage,
    verify_predictions,
    find_existing_version,
)


def test_model_name():

    assert MODEL_NAME == "car-price-rub"


def test_experiment_name():

    assert EXPERIMENT_NAME == "AutoValue-AI"


def test_tracking_uri():

    assert TRACKING_URI == "http://127.0.0.1:5055"


def test_stage_a():

    assert expected_stage("A") == "Production"


def test_stage_b():

    assert expected_stage("B") == "Staging"


def test_invalid_role():

    with pytest.raises(ValueError):

        expected_stage("C")


def test_equal_predictions():

    result = verify_predictions(
        [100000, 200000],
        [100000, 200000],
    )

    assert result == 0


def test_rounding_difference():

    result = verify_predictions(
        [100000, 200000],
        [100000.001, 200000.001],
    )

    assert result < 0.01


def test_different_predictions():

    with pytest.raises(ValueError):

        verify_predictions(
            [100000, 200000],
            [100001, 200000],
        )


def test_invalid_prediction():

    with pytest.raises(ValueError):

        verify_predictions(
            [100000],
            [np.nan],
        )


def test_negative_prediction():

    with pytest.raises(ValueError):

        verify_predictions(
            [100000],
            [-100000],
        )


def test_different_lengths():

    with pytest.raises(ValueError):

        verify_predictions(
            [100000, 200000],
            [100000],
        )


def test_empty_predictions():

    with pytest.raises(ValueError):

        verify_predictions([], [])


def test_existing_version():

    from types import SimpleNamespace

    versions = [

        SimpleNamespace(
            version="1",
            tags={"source_sha256": "abc"},
        ),

        SimpleNamespace(
            version="2",
            tags={"source_sha256": "def"},
        ),

    ]

    result = find_existing_version(
        versions,
        "abc",
    )

    assert result.version == "1"


def test_missing_version():

    result = find_existing_version(
        [],
        "abc",
    )

    assert result is None


def test_duplicate_versions():

    from types import SimpleNamespace

    versions = [

        SimpleNamespace(
            version="1",
            tags={"source_sha256": "abc"},
        ),

        SimpleNamespace(
            version="2",
            tags={"source_sha256": "abc"},
        ),

    ]

    with pytest.raises(ValueError):

        find_existing_version(
            versions,
            "abc",
        )