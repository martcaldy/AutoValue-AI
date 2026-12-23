"""
Первичное обучение базовой модели Ridge Regression.

Проект AutoValue AI.
Задача 8.1.3.

Команда запуска из корня проекта:

python -m src.train_baseline
"""

import ctypes
from ctypes import wintypes
from datetime import date
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from src.baseline import build_ridge_model
from src.features import MODEL
from src.splits import load_features


# Корневая папка проекта
ROOT = Path(__file__).resolve().parents[1]

# Папка с обработанными данными
DATA_DIR = ROOT / "data" / "interim"

# Размер первой обучающей выборки
SAMPLE_SIZE = 5000


# ============================================================
# 1. ИЗМЕРЕНИЕ ПОТРЕБЛЕНИЯ ПАМЯТИ В WINDOWS
# ============================================================

class ProcessMemoryCounters(ctypes.Structure):

    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_memory_usage():
    """Возвращает текущую и пиковую память процесса Python."""

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)

    kernel32 = ctypes.WinDLL(
        "kernel32",
        use_last_error=True
    )

    psapi = ctypes.WinDLL(
        "psapi",
        use_last_error=True
    )

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    ]

    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    process = kernel32.GetCurrentProcess()

    success = psapi.GetProcessMemoryInfo(
        process,
        ctypes.byref(counters),
        counters.cb
    )

    if not success:
        raise ctypes.WinError(ctypes.get_last_error())

    current_memory = counters.WorkingSetSize / (1024 ** 2)
    peak_memory = counters.PeakWorkingSetSize / (1024 ** 2)

    return current_memory, peak_memory


# ============================================================
# 2. СОПОСТАВЛЕНИЕ ХАРАКТЕРИСТИК И ЦЕН
# ============================================================

def align_targets(keys, targets):
    """
    Сопоставляет идентификаторы автомобилей с ценами.

    Сохраняет порядок автомобилей из обучающей выборки.
    """

    if keys["id"].null_count() > 0:
        raise ValueError("Обнаружены пустые ID автомобилей")

    if targets["id"].null_count() > 0:
        raise ValueError("Обнаружены пустые ID в таблице цен")

    if keys["id"].n_unique() != len(keys):
        raise ValueError("Повторяющиеся ID обучающей выборки")

    if targets["id"].n_unique() != len(targets):
        raise ValueError("Повторяющиеся ID в таблице цен")

    # Объединяем таблицы по идентификатору автомобиля
    joined = keys.select("id").join(
        targets.select("id", "price"),
        on="id",
        how="left",
        maintain_order="left",
        validate="1:1",
    )

    # Проверяем количество полученных строк
    if len(joined) != len(keys):
        raise ValueError("Количество строк не совпадает")

    # Проверяем порядок идентификаторов
    if not joined["id"].equals(keys["id"]):
        raise ValueError("Нарушен порядок автомобилей")

    # Проверяем отсутствие пропусков
    if joined["price"].null_count() > 0:
        raise ValueError("Обнаружены отсутствующие цены")

    # Преобразуем цены в массив NumPy
    y = joined["price"].cast(pl.Float64).to_numpy()

    # Проверяем отсутствие NaN и бесконечностей
    if not np.isfinite(y).all():
        raise ValueError("Обнаружены некорректные цены")

    # Стоимость должна быть положительной
    if np.any(y <= 0):
        raise ValueError("Обнаружены неположительные цены")

    return y


# ============================================================
# 3. ЗАГРУЗКА ЦЕЛЕВОЙ ПЕРЕМЕННОЙ
# ============================================================

def load_training_targets(keys):
    """
    Загружает цены только выбранных обучающих автомобилей.
    """

    # Запрещаем использование записей вне периода обучения
    if keys["date"].null_count() > 0:
        raise ValueError("Обнаружены пустые даты")

    if (
        keys["date"].min() < date(2023, 1, 1)
        or keys["date"].max() > date(2023, 9, 30)
    ):
        raise ValueError("Нарушены границы периода обучения")

    # Загружаем обе таблицы.
    # На этапе 7.4 отбор выполнялся без фильтра по цене.
    files = [
        DATA_DIR / "normalized.parquet",
        DATA_DIR / "suspicious.parquet",
    ]

    for file in files:
        if not file.exists():
            raise FileNotFoundError(
                f"Не найден файл {file}"
            )

    # В памяти получаем только ID и цены выбранных машин
    targets = (
        pl.scan_parquet(files)
        .filter(
            pl.col("date").is_between(
                date(2023, 1, 1),
                date(2023, 9, 30)
            )
        )
        .select("id", "price")
        .join(
            keys.select("id").lazy(),
            on="id",
            how="semi",
        )
        .collect(engine="streaming")
    )

    return align_targets(keys, targets)


# ============================================================
# 4. ОСНОВНАЯ ФУНКЦИЯ ОБУЧЕНИЯ
# ============================================================

def train_baseline():

    print("=" * 65)
    print("AUTOVALUE AI")
    print("Первое обучение модели Ridge Regression")
    print("=" * 65)

    total_start = perf_counter()

    # --------------------------------------------------------
    # Загрузка обучающих данных
    # --------------------------------------------------------

    print("\n[1/6] Загрузка обучающей выборки...")

    load_start = perf_counter()

    keys, X_train = load_features(
        "train_initial",
        SAMPLE_SIZE
    )

    y_train = load_training_targets(keys)

    load_time = perf_counter() - load_start

    print(f"Количество автомобилей: {len(X_train)}")
    print(f"Количество признаков: {X_train.width}")
    print(f"Количество цен: {len(y_train)}")
    print(f"Начало периода: {keys['date'].min()}")
    print(f"Конец периода: {keys['date'].max()}")
    print(f"Время загрузки: {load_time:.3f} сек.")


    # --------------------------------------------------------
    # Проверка обучающих данных
    # --------------------------------------------------------

    print("\n[2/6] Проверка данных...")

    if len(X_train) != SAMPLE_SIZE:
        raise ValueError("Неверный размер выборки")

    if len(X_train) != len(y_train):
        raise ValueError("Размеры X и y не совпадают")

    if tuple(X_train.columns) != tuple(MODEL):
        raise ValueError("Нарушен перечень признаков")

    if "price" in X_train.columns:
        raise ValueError("Обнаружена утечка цены")

    print("Проверки успешно пройдены.")

    print(f"Минимальная цена: {y_train.min():,.0f} ₽")
    print(f"Максимальная цена: {y_train.max():,.0f} ₽")
    print(f"Средняя цена: {y_train.mean():,.0f} ₽")
    print(f"Медианная цена: {np.median(y_train):,.0f} ₽")

    # Диагностика крайних значений.
    # Никакие строки автоматически не удаляем.
    extreme_count = np.sum(
        (y_train < 50000) | (y_train > 30000000)
    )

    print(f"Цен вне предварительного диапазона: {extreme_count}")


    # --------------------------------------------------------
    # Создание модели
    # --------------------------------------------------------

    print("\n[3/6] Создание модели Ridge...")

    model = build_ridge_model(
        alpha=1.0,
        log_target=False
    )

    print("Модель создана.")
    print("Alpha: 1.0")
    print("Solver: lsqr")
    print("Логарифмирование: выключено")


    # --------------------------------------------------------
    # Обучение модели
    # --------------------------------------------------------

    print("\n[4/6] Обучение модели...")

    memory_before, _ = get_memory_usage()

    train_start = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - train_start

    memory_after, peak_memory = get_memory_usage()

    print("Обучение завершено.")

    print(
        f"Время обучения: {training_time:.3f} сек."
    )

    print(
        f"Память до обучения: {memory_before:.2f} МиБ"
    )

    print(
        f"Память после обучения: {memory_after:.2f} МиБ"
    )

    print(
        f"Пиковая память процесса: {peak_memory:.2f} МиБ"
    )


    # --------------------------------------------------------
    # Исследование обученной модели
    # --------------------------------------------------------

    print("\n[5/6] Характеристики обученной модели...")

    ridge = model.named_steps["regressor"]

    print(
        f"Количество коэффициентов: {ridge.coef_.size}"
    )

    print(
        f"Свободный коэффициент: {ridge.intercept_:,.2f}"
    )

    print(
        f"Количество итераций: {ridge.n_iter_}"
    )

    if not np.isfinite(ridge.coef_).all():
        raise ValueError(
            "Обнаружены некорректные коэффициенты"
        )


    # --------------------------------------------------------
    # Получение первых прогнозов
    # --------------------------------------------------------

    print("\n[6/6] Получение первых прогнозов...")

    predictions = model.predict(X_train)

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Обнаружены некорректные прогнозы"
        )

    non_positive = np.sum(predictions <= 0)

    print(
        f"Минимальный прогноз: {predictions.min():,.0f} ₽"
    )

    print(
        f"Максимальный прогноз: {predictions.max():,.0f} ₽"
    )

    print(
        f"Неположительных прогнозов: {non_positive}"
    )


    # --------------------------------------------------------
    # Вывод примеров
    # --------------------------------------------------------

    print("\nПервые пять автомобилей:")
    print("-" * 65)

    for i in range(5):

        car = X_train.row(i, named=True)

        actual_price = y_train[i]
        predicted_price = predictions[i]

        difference = predicted_price - actual_price

        print(f"\nАвтомобиль № {i + 1}")
        print(f"Марка: {car['brand']}")
        print(f"Модель: {car['model']}")
        print(f"Возраст: {car['vehicle_age']} лет")
        print(f"Пробег: {car['km']:,.0f} км")

        print(
            f"Цена объявления: {actual_price:,.0f} ₽"
        )

        print(
            f"Прогноз модели: {predicted_price:,.0f} ₽"
        )

        print(
            f"Отклонение: {difference:+,.0f} ₽"
        )

        print("-" * 65)


    # --------------------------------------------------------
    # Завершение программы
    # --------------------------------------------------------

    total_time = perf_counter() - total_start

    print("\n" + "=" * 65)
    print("ПЕРВОЕ ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print("=" * 65)

    print(f"Общее время работы: {total_time:.3f} сек.")

    print(
        "Прогнозы получены на обучающей выборке."
    )

    print(
        "Оценка качества на отложенных данных "
        "будет выполнена отдельно."
    )

    return model


if __name__ == "__main__":
    train_baseline()