"""
AutoValue AI.

Улучшенная нейронная сеть MLP-F.

Конфигурация выбрана по результатам
диагностики задачи 8.2.5.1.
"""

from sklearn.compose import TransformedTargetRegressor

from src.mlp import build_mlp_model


# ============================================================
# 1. Зафиксированные параметры нейросети
# ============================================================

HIDDEN_LAYERS = (128, 64)

LEARNING_RATE = 0.0005

EPOCHS = 24

BATCH_SIZE = 128

ALPHA = 0.001

RANDOM_STATE = 42


# ============================================================
# 2. Создание модели
# ============================================================

def build_mlp_f() -> TransformedTargetRegressor:

    """
    Создаёт новую необученную модель MLP-F.

    Особенности:
    - два скрытых слоя;
    - оптимизатор Adam;
    - перемешивание обучающих примеров;
    - исключение года публикации;
    - логарифмирование цены;
    - стандартизация целевой переменной.
    """

    # Создаём существующий базовый конвейер.

    model = build_mlp_model(
        epochs=EPOCHS
    )

    # Получаем нейронную сеть.

    network = model.regressor["regressor"]

    # Устанавливаем выбранные настройки.

    network.set_params(
        hidden_layer_sizes=HIDDEN_LAYERS,
        learning_rate_init=LEARNING_RATE,
        max_iter=EPOCHS,
        batch_size=BATCH_SIZE,
        alpha=ALPHA,
        random_state=RANDOM_STATE,
        shuffle=True,
        early_stopping=False,
        n_iter_no_change=EPOCHS + 1,
    )

    # Получаем механизм обработки признаков.

    preprocessing = model.regressor["preprocessing"]

    columns = preprocessing["columns"]

    # Получаем числовые признаки.

    name, transformer, features = (
        columns.transformers[0]
    )

    if name != "numeric":

        raise ValueError(
            "Не найден числовой преобразователь"
        )

    if "listing_year" not in features:

        raise ValueError(
            "Признак listing_year отсутствует"
        )

    # Создаём новый список числовых признаков.

    filtered_features = [

        feature

        for feature in features

        if feature != "listing_year"

    ]

    # Заменяем список только в текущем экземпляре.

    columns.transformers[0] = (
        name,
        transformer,
        filtered_features,
    )

    return model