"""Проверки подготовки первого запуска. Модели не обучаются."""
from datetime import date

import numpy as np
import polars as pl
import pytest

from src.features import MODEL
from src.train_mlp import split_sample, save_curve, score


def sample():
    ids = np.arange(5000, 0, -1)
    dates = [date(2023, 9, 1)] * 515 + [date(2023, 8, 31)] * 4485
    keys = pl.DataFrame({"id": ids, "date": dates})
    x = pl.DataFrame({name: ids for name in MODEL})
    return keys, x, ids * 100.


def test_alignment():
    train, check = split_sample(*sample())
    for (x, y), start, stop in [(train, 1, 4486), (check, 4486, 5001)]:
        assert x["km"].to_list() == list(range(start, stop))
        np.testing.assert_array_equal(y, x["km"].to_numpy() * 100)
        assert tuple(x.columns) == MODEL


@pytest.mark.parametrize("case", ["date", "count", "duplicate", "price", "nan", "leak", "size"])
def test_invalid_sample(case):
    keys, x, y = sample()
    if case == "date":
        keys[0, "date"] = date(2024, 9, 1)
    if case == "count":
        keys[0, "date"] = date(2023, 8, 1)
    if case == "duplicate":
        keys[0, "id"] = keys[1, "id"]
    if case == "price":
        y[1] = 0
    if case == "nan":
        y[1] = np.nan
    if case == "leak":
        x = x.with_columns(pl.lit(100).alias("price"))
    if case == "size":
        y = y[:-1]
    with pytest.raises(ValueError):
        split_sample(keys, x, y)


def test_score():
    result = score([100, 200], [0, 220])
    assert result["MAE"] == 60
    assert result["NonPositiveCount"] == 1
    assert result["HitRate_15"] == 50
    with pytest.raises(ValueError):
        score([100, 200], [np.inf, 220])


def test_curve(tmp_path):
    path = tmp_path / "test.png"
    save_curve(np.linspace(1., .3, 20), path)
    assert path.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError):
        save_curve([1.] * 19, path)

