import numpy as np
import pytest
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.baseline import build_ridge_model


def test_default_pipeline():
    model = build_ridge_model()
    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["preprocessing", "regressor"]
    assert list(model["preprocessing"].named_steps) == ["schema", "columns", "csr"]
    ridge = model["regressor"]
    assert isinstance(ridge, Ridge)
    assert (ridge.alpha, ridge.solver, ridge.tol, ridge.max_iter) == (1.0, "lsqr", 1e-4, 1000)
    assert not hasattr(ridge, "coef_")


def test_log_target():
    model = build_ridge_model(alpha=2.5, log_target=True)
    assert isinstance(model, TransformedTargetRegressor)
    assert isinstance(model.regressor, Pipeline)
    assert model.regressor["regressor"].alpha == 2.5
    assert model.check_inverse and not hasattr(model, "regressor_")
    prices = np.array([0, 50000, 1_950_000, 30_000_000])
    np.testing.assert_allclose(model.func(prices), np.log1p(prices))
    np.testing.assert_allclose(model.inverse_func(model.func(prices)), prices)


@pytest.mark.parametrize("alpha", [0, 0.1, 3, np.float64(5.5)])
def test_independent_and_cloneable(alpha):
    first = build_ridge_model(alpha)
    second = build_ridge_model(alpha)
    assert first["preprocessing"] is not second["preprocessing"]
    assert first["regressor"] is not second["regressor"]
    first.set_params(regressor__alpha=99)
    assert second["regressor"].alpha == alpha
    assert clone(second)["regressor"].alpha == alpha
    assert clone(build_ridge_model(alpha, True)).regressor["regressor"].alpha == alpha


@pytest.mark.parametrize("alpha", [True, False, "1", None, 1j])
def test_bad_alpha_type(alpha):
    with pytest.raises(TypeError, match="alpha"):
        build_ridge_model(alpha)


@pytest.mark.parametrize("alpha", [-0.1, np.nan, np.inf, -np.inf])
def test_bad_alpha_value(alpha):
    with pytest.raises(ValueError, match="alpha"):
        build_ridge_model(alpha)


@pytest.mark.parametrize("value", [0, 1, "False", None])
def test_bad_log_flag(value):
    with pytest.raises(TypeError, match="log_target"):
        build_ridge_model(log_target=value)

