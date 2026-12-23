"""Конструктор базовой модели оценки цены объявления."""
from math import isfinite
from numbers import Real

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_ridge_model(
    alpha: float = 1.0,
    log_target: bool = False,
) -> Pipeline | TransformedTargetRegressor:
    """Создать независимую модель Ridge с прогнозом в рублях.

    При alpha=0 штраф отключён. При log_target=True модель обучается
    на log1p цены, а predict возвращает результат после expm1.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError("alpha должен быть вещественным числом")
    if not isfinite(alpha) or alpha < 0:
        raise ValueError("alpha должен быть конечным и неотрицательным")
    if not isinstance(log_target, bool):
        raise TypeError("log_target должен быть True или False")

    pipeline = Pipeline([
        ("preprocessing", build_preprocessor()),
        ("regressor", Ridge(alpha=alpha, solver="lsqr", tol=1e-4, max_iter=1000)),
    ])
    if log_target:
        return TransformedTargetRegressor(
            regressor=pipeline,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=True,
        )
    return pipeline

