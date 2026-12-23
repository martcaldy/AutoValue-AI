"""
Тестирование механизма обнаружения дрейфа.
"""

import numpy as np
import pandas as pd
import pytest

from src.drift import (
    detect_drift,
    numeric_drift,
    categorical_drift,
    simulate_mileage_drift,
    validate_ids,
)


def test_identical_distributions():

    values = np.arange(1000)

    result = numeric_drift(values, values)

    assert result["D"] == 0
    assert result["p_value"] == 1
    assert not result["drift"]


def test_large_shift():

    reference = np.arange(1000)
    current = reference + 5000

    result = numeric_drift(reference, current)

    assert result["D"] == 1
    assert result["p_value"] < 0.01
    assert result["drift"]


def test_small_effect():

    assert not detect_drift(
        statistic=0.02,
        p_value=0.000001,
    )


def test_insufficient_significance():

    assert not detect_drift(
        statistic=0.20,
        p_value=0.05,
    )


def test_boundary():

    assert detect_drift(
        statistic=0.10,
        p_value=0.009,
    )

    assert not detect_drift(
        statistic=0.10,
        p_value=0.01,
    )


@pytest.mark.parametrize(
    "statistic,p_value",
    [
        (-1, 0.001),
        (1.5, 0.001),
        (0.2, -1),
        (0.2, 1.2),
        (np.nan, 0.001),
        (0.2, np.nan),
    ],
)
def test_invalid_statistics(statistic, p_value):

    with pytest.raises(ValueError):

        detect_drift(statistic, p_value)


def test_missing_numeric_values():

    reference = [1, 2, 3, np.nan]
    current = [1, 2, 3]

    result = numeric_drift(reference, current)

    assert result["D"] == 0
    assert result["reference_missing"] == 1
    assert result["current_missing"] == 0


def test_empty_numeric_values():

    with pytest.raises(ValueError):

        numeric_drift([], [1, 2, 3])


def test_all_missing_numeric_values():

    with pytest.raises(ValueError):

        numeric_drift(
            [np.nan, np.nan],
            [1, 2, 3],
        )


def test_same_categories():

    result = categorical_drift(
        ["A", "B", "A", "B"],
        ["B", "A", "B", "A"],
    )

    assert result["TVD"] == pytest.approx(0)


def test_different_categories():

    result = categorical_drift(
        ["A", "A", "A"],
        ["B", "B", "B"],
    )

    assert result["TVD"] == pytest.approx(1)


def test_category_share_change():

    result = categorical_drift(
        ["A", "A", "B", "B"],
        ["A", "A", "A", "B"],
    )

    assert result["TVD"] == pytest.approx(0.25)


def test_missing_categories():

    result = categorical_drift(
        ["A", None],
        ["A", "A"],
    )

    assert result["TVD"] == pytest.approx(0.5)


def test_empty_categories():

    with pytest.raises(ValueError):

        categorical_drift([], ["A"])


def test_simulation_does_not_modify_source():

    original = pd.DataFrame({
        "km": [10000, 50000, 100000],
        "vehicle_age": [1, 5, 10],
        "annual_mileage": [10000, 10000, 10000],
    })

    saved = original.copy(deep=True)

    changed = simulate_mileage_drift(original)

    pd.testing.assert_frame_equal(original, saved)

    assert changed["km"].tolist() == [
        60000,
        100000,
        150000,
    ]

    assert changed["annual_mileage"].tolist() == [
        60000,
        20000,
        15000,
    ]


def test_zero_age_simulation():

    frame = pd.DataFrame({
        "km": [1000],
        "vehicle_age": [0],
        "annual_mileage": [1000],
    })

    result = simulate_mileage_drift(frame)

    assert pd.isna(result["annual_mileage"].iloc[0])


def test_invalid_shift():

    with pytest.raises(ValueError):

        simulate_mileage_drift(
            pd.DataFrame({
                "km": [1000],
                "vehicle_age": [1],
            }),
            shift=-50000,
        )


def test_overlapping_ids():

    with pytest.raises(ValueError):

        validate_ids([1, 2, 3], [3, 4, 5])


def test_unique_ids():

    validate_ids([1, 2, 3], [4, 5, 6])


def test_duplicate_ids():

    with pytest.raises(ValueError):

        validate_ids([1, 1, 2], [4, 5, 6])

def test_simulation_preserves_missing_mask():
    source = pd.DataFrame({
        "km": [1000, 2000, 3000, np.nan, 4000],
        "vehicle_age": [0, -1, np.nan, 5, 2],
        "annual_mileage": [np.nan, np.nan, np.nan, np.nan, 2000],
    })
    result = simulate_mileage_drift(source)
    assert result.annual_mileage.isna().equals(source.annual_mileage.isna())
    assert result.annual_mileage.iloc[-1] == 27000


def test_report_rejects_mixed_runs(tmp_path):
    import json
    from src.drift_report import read_results
    directory = tmp_path / "control"
    directory.mkdir()
    (directory / "metrics.json").write_text(json.dumps({"run_id": "999"}))
    with pytest.raises(ValueError, match="run"):
        read_results(tmp_path)
