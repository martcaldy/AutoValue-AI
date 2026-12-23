import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy.sparse import isspmatrix_csr
from sklearn.base import clone

from src.features import MODEL
from src.preprocessing import NUMERIC_FEATURES, CATEGORICAL_FEATURES, build_preprocessor


def cars():
    data = pd.DataFrame({k: [1]*12 if k in NUMERIC_FEATURES else ["a"]*12 for k in MODEL})
    data["km"] = [0, 10, 20, np.nan]*3
    data["brand"] = ["Toyota"]*6 + ["Kia"]*5 + ["Rare"]
    data["model"] = ["Camry"]*6 + ["K5"]*6
    data["generation"] = [1.0]*6 + [np.nan]*6
    data["restyling"] = 0
    data["listing_month"] = 3
    return data


def test_schema_and_sparse():
    assert len(NUMERIC_FEATURES) == 7 and len(CATEGORICAL_FEATURES) == 11
    assert set(NUMERIC_FEATURES + CATEGORICAL_FEATURES) == set(MODEL)
    pipe = clone(build_preprocessor())
    a = cars()
    z = pipe.fit_transform(pl.from_pandas(a))
    assert isspmatrix_csr(z) and np.isfinite(z.data).all()
    assert z.shape == (len(a), len(pipe.get_feature_names_out()))
    assert (z != pipe.transform(a[list(reversed(MODEL))])).nnz == 0


def test_train_only_median_and_scaling():
    pipe = build_preprocessor()
    z = pipe.fit_transform(cars())
    names = list(pipe.get_feature_names_out())
    km = z[:, names.index("numeric__km")].toarray().ravel()
    assert km[3] == pytest.approx(km[1])
    assert km.mean() == pytest.approx(0) and km.std() == pytest.approx(1)
    assert "numeric__missingindicator_km" in names
    pipe.transform(cars().assign(km=999999))
    assert (pipe.transform(cars()) != z).nnz == 0


def test_unknown_and_missing_categories():
    a = cars()
    pipe = build_preprocessor().fit(a)
    names = list(pipe.get_feature_names_out())
    b = a.iloc[:1].assign(brand="Other", model="Other", generation=None)
    z = pipe.transform(b)
    assert z[0,names.index("categorical__brand_infrequent_sklearn")] == 1
    assert z[0,names.index("categorical__generation_unknown")] == 1
    assert all(z[0,i] == 0 for i,k in enumerate(names) if k.startswith("categorical__model_"))
    assert (pipe.transform(a) != pipe.transform(a.assign(restyling=0.0))).nnz == 0


@pytest.mark.parametrize("extra", ["price", "id", "review", "price_flag", "repeat_group"])
def test_forbidden(extra):
    a = cars()
    pipe = build_preprocessor().fit(a)
    bad = a.assign(**{extra: 1})
    with pytest.raises(ValueError):
        pipe.transform(bad)
    with pytest.raises(ValueError):
        build_preprocessor().fit(bad)


def test_missing_and_empty_columns():
    a = cars()
    with pytest.raises(ValueError):
        build_preprocessor().fit(a.drop(columns="brand"))
    z = build_preprocessor().fit_transform(a.assign(liters=np.nan))
    assert np.isfinite(z.data).all()

