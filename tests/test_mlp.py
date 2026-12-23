"""Технические проверки MLP на синтетических данных."""
import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from src.features import MODEL
from src.mlp import build_mlp_model
from src.preprocessing import NUMERIC_FEATURES


@pytest.fixture(scope="module")
def sample():
    i = np.arange(256)
    x = pd.DataFrame({
        key: i % 8 + 1 if key in NUMERIC_FEATURES or key in
        ("generation", "restyling", "listing_month")
        else np.where(i % 2, "a", "b")
        for key in MODEL
    })
    x["km"] = i * 500
    x["listing_year"] = 2023
    return x, 900_000.0 - i * 1500


def fit_short(x, y):
    # Две эпохи намеренно ограничивают обучение для проверки конструкции.
    with pytest.warns(ConvergenceWarning, match="Maximum iterations"):
        return build_mlp_model(epochs=2).fit(x, y)


@pytest.fixture(scope="module")
def fitted(sample):
    return fit_short(*sample)


def test_architecture_and_independence():
    model = build_mlp_model()
    assert isinstance(model, TransformedTargetRegressor)
    net = model.regressor["regressor"]
    assert isinstance(net, MLPRegressor)
    assert net.hidden_layer_sizes == (128, 64)
    assert (net.activation, net.solver, net.random_state) == ("relu", "adam", 42)
    assert (net.batch_size, net.alpha, net.learning_rate_init) == (128, .001, .001)
    assert not net.early_stopping and not net.shuffle
    assert net.max_iter == 80 and net.n_iter_no_change == 81
    assert not hasattr(model, "regressor_")
    for other in (clone(model), build_mlp_model()):
        assert other.regressor["preprocessing"] is not model.regressor["preprocessing"]
        assert other.regressor["regressor"] is not net
        assert other.transformer is not model.transformer


@pytest.mark.parametrize("epochs", [20, 40, np.int64(80)])
def test_epochs(epochs):
    net = build_mlp_model(epochs=epochs).regressor["regressor"]
    assert net.max_iter == epochs < net.n_iter_no_change


@pytest.mark.parametrize("epochs", [True, False, 2.5, "20", None])
def test_epoch_type(epochs):
    with pytest.raises(TypeError):
        build_mlp_model(epochs=epochs)


@pytest.mark.parametrize("epochs", [0, -1])
def test_epoch_range(epochs):
    with pytest.raises(ValueError):
        build_mlp_model(epochs=epochs)


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
def test_invalid_price(sample, bad):
    x, y = sample
    prices = y.copy()
    prices[0] = bad
    with pytest.raises(ValueError):
        build_mlp_model(2).fit(x, prices)


def test_shapes_and_epochs(fitted, sample):
    x, _ = sample
    pipe = fitted.regressor_
    width = pipe["preprocessing"].transform(x).shape[1]
    net = pipe["regressor"]
    assert [a.shape for a in net.coefs_] == [(width, 128), (128, 64), (64, 1)]
    assert net.out_activation_ == "identity"
    assert net.n_iter_ == len(net.loss_curve_) == 2
    assert np.isfinite(net.loss_curve_).all()


def test_target_and_rubles(fitted, sample):
    x, y = sample
    log = np.log1p(y)
    z = fitted.transformer_.transform(y[:, None])
    np.testing.assert_allclose(z.ravel(), (log - log.mean()) / log.std())
    np.testing.assert_allclose(fitted.transformer_.inverse_transform(z).ravel(), y)
    raw = fitted.regressor_.predict(x)
    expected = np.expm1(raw * log.std() + log.mean())
    np.testing.assert_allclose(fitted.predict(x), expected)


def test_reproducible_and_unseen(fitted, sample):
    x, y = sample
    other = fit_short(pl.from_pandas(x), y)
    unseen = x.head(3).copy()
    unseen.loc[0, "brand"] = "never_seen"
    unseen.loc[1, "km"] = np.nan
    pred = fitted.predict(unseen)
    assert pred.shape == (3,) and np.isfinite(pred).all()
    np.testing.assert_allclose(pred, other.predict(pl.from_pandas(unseen)), rtol=1e-10)


def test_price_leakage(fitted, sample):
    x, y = sample
    with pytest.raises(ValueError, match="price"):
        fitted.predict(x.assign(price=y))

