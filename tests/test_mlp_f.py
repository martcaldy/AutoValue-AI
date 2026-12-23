"""
AutoValue AI.

Тестирование улучшенной нейронной сети MLP-F.
"""

import numpy as np
import pandas as pd
import pytest

from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from src.features import MODEL

from src.preprocessing import NUMERIC_FEATURES

from src.selected_mlp import build_selected_mlp

from src.mlp_f import build_mlp_f


# ============================================================
# 1. Проверка архитектуры
# ============================================================

def test_mlp_f_architecture():

    model = build_mlp_f()

    network = model.regressor["regressor"]

    assert isinstance(network, MLPRegressor)

    assert network.hidden_layer_sizes == (128, 64)

    assert network.activation == "relu"

    assert network.solver == "adam"


# ============================================================
# 2. Проверка параметров обучения
# ============================================================

def test_mlp_f_parameters():

    model = build_mlp_f()

    network = model.regressor["regressor"]

    assert network.learning_rate_init == 0.0005

    assert network.max_iter == 24

    assert network.batch_size == 128

    assert network.alpha == 0.001

    assert network.random_state == 42

    assert network.shuffle is True

    assert network.early_stopping is False

    assert network.n_iter_no_change == 25


# ============================================================
# 3. Проверка исключения года публикации
# ============================================================

def test_year_removed():

    model = build_mlp_f()

    preprocessing = model.regressor["preprocessing"]

    columns = preprocessing["columns"]

    numeric_features = columns.transformers[0][2]

    assert "listing_year" not in numeric_features

    assert len(numeric_features) == 6


# ============================================================
# 4. Защита первоначальной модели
# ============================================================

def test_original_model_unchanged():

    build_mlp_f()

    original = build_selected_mlp()

    network = original.regressor["regressor"]

    assert network.shuffle is False

    assert network.max_iter == 15

    preprocessing = original.regressor["preprocessing"]

    numeric_features = (
        preprocessing["columns"].transformers[0][2]
    )

    assert "listing_year" in numeric_features


# ============================================================
# 5. Независимость экземпляров
# ============================================================

def test_independent_models():

    first = build_mlp_f()

    second = build_mlp_f()

    assert first is not second

    assert (
        first.regressor["regressor"]
        is not second.regressor["regressor"]
    )

    assert (
        first.regressor["preprocessing"]
        is not second.regressor["preprocessing"]
    )


# ============================================================
# 6. Возможность клонирования модели
# ============================================================

def test_clone_model():

    model = build_mlp_f()

    cloned = clone(model)

    network = cloned.regressor["regressor"]

    assert network.max_iter == 24

    assert network.shuffle is True

    assert network.learning_rate_init == 0.0005


# ============================================================
# 7. Проверка отсутствия обучения при создании
# ============================================================

def test_model_is_untrained():

    model = build_mlp_f()

    assert not hasattr(model, "regressor_")


# ============================================================
# 8. Проверка независимости прогноза от года публикации
# ============================================================

def test_prediction_independent_of_listing_year():

    i = np.arange(256)

    X = pd.DataFrame({

        key: (
            i % 8 + 1
            if key in NUMERIC_FEATURES
            or key in (
                "generation",
                "restyling",
                "listing_month"
            )
            else np.where(i % 2, "a", "b")
        )

        for key in MODEL

    })

    X["listing_year"] = 2023

    X["km"] = i * 500

    y = 1000000.0 - i * 1500

    model = build_mlp_f()

    # Для технической проверки достаточно двух эпох.
    model.set_params(
        regressor__regressor__max_iter=2
    )

    with pytest.warns(ConvergenceWarning):

        model.fit(X, y)

    first = model.predict(X)

    changed = X.copy()

    changed["listing_year"] = 2025

    second = model.predict(changed)

    np.testing.assert_allclose(
        first,
        second,
        rtol=0,
        atol=0
    )