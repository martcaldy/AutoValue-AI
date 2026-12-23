import json

import numpy as np
import pandas as pd
import pytest

from src import persistence as p
from src.baseline import build_ridge_model
from src.preprocessing import NUMERIC_FEATURES


def sample():
    return pd.DataFrame({
        col: range(1, 9) if col in NUMERIC_FEATURES or col in
        ("generation", "restyling", "listing_month") else ["a"] * 8
        for col in p.MODEL
    })


@pytest.mark.parametrize("name", ["ridge", "ridge_log"])
def test_roundtrip(tmp_path, name):
    x = sample()
    model = build_ridge_model(log_target=name == "ridge_log").fit(
        x, np.arange(1, 9) * 100000
    )
    x.loc[0, "brand"] = "new"
    x.loc[1, "km"] = np.nan
    p.save(tmp_path, name, model, {}, {}, model.predict(x))
    loaded = p.load_model(name, tmp_path)
    np.testing.assert_array_equal(loaded.predict(x), model.predict(x))


@pytest.mark.parametrize("field", ["name", "features", "versions", "file"])
def test_reject_before_load(tmp_path, monkeypatch, field):
    x = sample()
    model = build_ridge_model().fit(x, np.arange(1, 9))
    p.save(tmp_path, "ridge", model, {}, {}, model.predict(x))
    folder = tmp_path / "ridge"
    path = folder / "metadata.json"
    if field == "file":
        with (folder / "model.joblib").open("ab") as stream:
            stream.write(b"damage")
    else:
        info = json.loads(path.read_text(encoding="utf8"))
        info[field] = None
        p.write_json(path, info)
    monkeypatch.setattr(p.joblib, "load", lambda *a: pytest.fail("unsafe load"))
    with pytest.raises(ValueError):
        p.load_model("ridge", tmp_path)


def test_unknown_model():
    with pytest.raises(ValueError):
        p.load_model("../other")


def test_prediction_order():
    assert p.digest([1., 2.]) != p.digest([2., 1.])

