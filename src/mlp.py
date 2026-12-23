"""Конструктор полносвязной сети для оценки цены объявления в рублях."""
from numbers import Integral

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.preprocessing import build_preprocessor


def _log_price(prices):
    """Проверить цены до логарифмирования, пока они выражены в рублях."""
    if not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError("Цены должны быть конечными и положительными")
    return np.log1p(prices)


def build_mlp_model(epochs: int = 80) -> TransformedTargetRegressor:
    """Создать независимую необученную MLP с прогнозом в рублях.

    Перед fit вызывающий код упорядочивает признаки и цены по дате и ID.
    Прогноз не округляется и не обрезается для честной оценки ошибок.
    """
    if isinstance(epochs, bool) or not isinstance(epochs, Integral):
        raise TypeError("epochs должен быть целым числом")
    epochs = int(epochs)
    if epochs < 1:
        raise ValueError("epochs должен быть положительным")

    network = MLPRegressor(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        alpha=0.001,
        batch_size=128,
        random_state=42,
        shuffle=False,
        early_stopping=False,
        max_iter=epochs,
        # Для сравнения фиксированных бюджетов не останавливаемся по плато.
        n_iter_no_change=epochs + 1,
    )
    regressor = Pipeline([
        ("preprocessing", build_preprocessor()),
        ("regressor", network),
    ])
    target = Pipeline([
        ("log", FunctionTransformer(_log_price, inverse_func=np.expm1)),
        ("scale", StandardScaler()),
    ])
    return TransformedTargetRegressor(
        regressor=regressor,
        transformer=target,
        check_inverse=True,
    )

