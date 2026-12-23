"""Named estimators so PyCaret can distinguish the three target transforms."""
from sklearn.compose import TransformedTargetRegressor
from lightgbm import LGBMRegressor
from src.baseline import build_ridge_model
from src.mlp_f import build_mlp_f


class RidgeLog(TransformedTargetRegressor):
    pass


class LightGBMLog(TransformedTargetRegressor):
    pass


class MLP_F(TransformedTargetRegressor):
    pass


def candidates():
    ridge = build_ridge_model(log_target=True)
    boost = build_ridge_model(log_target=True)
    boost.regressor.set_params(regressor=LGBMRegressor(
        n_estimators=300, learning_rate=.05, num_leaves=31,
        random_state=42, n_jobs=1, verbosity=-1, deterministic=True,
        force_col_wise=True))
    return [cls(**model.get_params(deep=False)) for cls, model in (
        (RidgeLog, ridge), (LightGBMLog, boost), (MLP_F, build_mlp_f()))]

