"""Настройки для временной проверки после подбора 20261222_235646_945426."""
from sklearn.compose import TransformedTargetRegressor

from src.mlp import build_mlp_model


def build_selected_mlp() -> TransformedTargetRegressor:
    """Новый необученный конвейер с согласованными параметрами 8.2.4."""
    model = build_mlp_model(epochs=15)
    model.regressor["regressor"].set_params(
        hidden_layer_sizes=(128, 64),
        learning_rate_init=0.0005,
        batch_size=128,
        alpha=0.001,
        random_state=42,
    )
    return model

