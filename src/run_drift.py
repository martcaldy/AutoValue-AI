"""
AutoValue AI.

Мониторинг дрейфа на реальных автомобильных объявлениях.
"""

import argparse
import json

from datetime import datetime, date
from time import perf_counter

import numpy as np
import pandas as pd
import polars as pl
import scipy

from matplotlib.figure import Figure

from src.splits import (
    ROOT,
    DIR,
    INPUT,
    WINDOWS,
    load_features,
    window,
    sha,
)

from src.drift import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    PROTOCOL_VERSION,
    P_VALUE_THRESHOLD,
    KS_THRESHOLD,
    MILEAGE_SHIFT,
    numeric_drift,
    categorical_drift,
    simulate_mileage_drift,
    validate_ids,
    category_shares,
    clean_numeric,
)


EXPECTED_ROWS = {
    "reference": 166806,
    "control": 166805,
    "current": 1428489,
}


REPORT_ROOT = (
    ROOT
    / "docs"
    / "reports"
    / "drift"
)


# ============================================================
# 1. Служебные функции
# ============================================================

def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def print_header(text):

    print()
    print("=" * 72)
    print(text)
    print("=" * 72)


def verify_price_sources():

    manifest = json.loads(
        (DIR / "data_manifest.json").read_text(
            encoding="utf-8"
        )
    )

    for path in INPUT:

        name = path.relative_to(ROOT).as_posix()

        if sha(path) != manifest["inputs"][name]:

            raise ValueError(
                f"Изменился исходный файл {name}"
            )


# ============================================================
# 2. Загрузка выборки
# ============================================================

def load_sample(role):

    if role not in EXPECTED_ROWS:

        raise ValueError(
            f"Недопустимая выборка {role}"
        )

    print(f"\nЗагрузка {role}...")

    keys, features = load_features(role)

    expected = EXPECTED_ROWS[role]

    if len(keys) != expected:

        raise ValueError(
            f"Неожиданный размер {role}"
        )

    if keys["id"].n_unique() != expected:

        raise ValueError(
            "Обнаружены повторяющиеся ID"
        )

    if keys["id"].null_count() > 0:

        raise ValueError(
            "Обнаружены пустые ID"
        )

    if keys["date"].null_count() > 0:

        raise ValueError(
            "Обнаружены пустые даты"
        )

    start, end = WINDOWS[role]

    if (
        keys["date"].min() < date.fromisoformat(start)
        or keys["date"].max() > date.fromisoformat(end)
    ):

        raise ValueError(
            "Нарушены временные границы"
        )

    columns = (

        NUMERIC_FEATURES

        + CATEGORICAL_FEATURES

    )

    data = features.select(
        *columns
    ).to_pandas()

    data["id"] = keys["id"].to_numpy()

    print(f"Автомобилей: {len(data):,}")

    print(f"Начало периода: {keys['date'].min()}")

    print(f"Конец периода: {keys['date'].max()}")

    print(
        f"Медианный пробег: "
        f"{data['km'].median():,.0f} км"
    )

    return keys, data


# ============================================================
# 3. Отдельная загрузка цен
# ============================================================

def load_prices(keys, role):

    if role not in EXPECTED_ROWS:

        raise ValueError(
            "Загрузка цен запрещена"
        )

    prices = (

        pl.scan_parquet(INPUT)

        .filter(window(role))

        .select(
            "id",
            "date",
            "price",
        )

        .join(
            keys.select("id", "date").lazy(),
            on=["id", "date"],
            how="semi",
        )

        .collect(engine="streaming")

    )

    joined = keys.join(

        prices,

        on=["id", "date"],

        how="left",

        validate="1:1",

        maintain_order="left",

    )

    if len(joined) != len(keys):

        raise ValueError(
            "Ошибка сопоставления цен"
        )

    if not joined["id"].equals(keys["id"]):

        raise ValueError(
            "Нарушен порядок ID"
        )

    values = joined["price"].to_numpy()

    return values


# ============================================================
# 4. Числовые признаки
# ============================================================

def analyze_numeric(reference, current):

    rows = []

    for feature in NUMERIC_FEATURES:

        result = numeric_drift(
            reference[feature],
            current[feature],
        )

        result["feature"] = feature

        rows.append(result)

    return pd.DataFrame(rows)


# ============================================================
# 5. Категориальные признаки
# ============================================================

def analyze_categories(reference, current):

    rows = []

    for feature in CATEGORICAL_FEATURES:

        result = categorical_drift(
            reference[feature],
            current[feature],
        )

        result["feature"] = feature

        rows.append(result)

    return pd.DataFrame(rows)


# ============================================================
# 6. Изменение популярности автомобильных марок
# ============================================================

def analyze_brands(reference, current):

    ref = category_shares(
        reference["brand"]
    )

    cur = category_shares(
        current["brand"]
    )

    table = pd.concat(
        [ref, cur],
        axis=1,
    ).fillna(0)

    table.columns = [
        "Reference_percent",
        "Current_percent",
    ]

    table = table * 100

    table["Change_pp"] = (

        table["Current_percent"]

        - table["Reference_percent"]

    )

    table.index.name = "Brand"

    return table.sort_values(
        "Current_percent",
        ascending=False,
    )


# ============================================================
# 7. Выбранные китайские марки
# ============================================================

def selected_chinese_brands(data):

    brands = {

        "chery",
        "haval",
        "geely",
        "changan",
        "exeed",
        "omoda",
        "jaecoo",
        "tank",
        "jetour",
        "jac",
        "gac",
        "byd",
        "great wall",
        "lifan",
        "zeekr",
        "hongqi",
        "faw",
        "dongfeng",
        "voyah",
        "li auto",

    }

    normalized = (

        data["brand"]

        .astype("string")

        .str.strip()

        .str.lower()

        .str.replace("-", " ", regex=False)

        .str.replace("_", " ", regex=False)

    )

    return float(
        normalized.isin(brands).mean() * 100
    )


# ============================================================
# 8. Построение функций распределения
# ============================================================

def plot_ecdf(
    reference,
    current,
    title,
    label,
    path,
):

    ref, _ = clean_numeric(reference)

    cur, _ = clean_numeric(current)

    fig = Figure(
        figsize=(12, 6),
        layout="constrained",
    )

    ax = fig.subplots()

    for values, name, color in [

        (ref, "Эталон", "#176C86"),

        (cur, "Сравниваемая выборка", "#E47731"),

    ]:

        ordered = np.sort(values)

        positions = np.linspace(
            0,
            len(ordered) - 1,
            min(5000, len(ordered)),
            dtype=int,
        )

        ax.step(
            ordered[positions],
            (positions + 1) / len(ordered),
            where="post",
            label=name,
            color=color,
            linewidth=2,
        )

    right = max(
        np.quantile(ref, 0.99),
        np.quantile(cur, 0.99),
    )

    if right > 0:

        ax.set_xlim(0, right)

    ax.set_title(title, fontsize=15)

    ax.set_xlabel(label)

    ax.set_ylabel("Накопленная доля автомобилей")

    ax.grid(alpha=0.25)

    ax.legend()

    fig.savefig(path, dpi=160)


# ============================================================
# 9. График статистик KS
# ============================================================

def plot_statistics(numeric, folder):

    ordered = numeric.sort_values("D")

    colors = [

        "#D9534F" if value else "#287D91"

        for value in ordered["drift"]

    ]

    fig = Figure(
        figsize=(11, 6),
        layout="constrained",
    )

    ax = fig.subplots()

    bars = ax.barh(
        ordered["feature"],
        ordered["D"],
        color=colors,
    )

    ax.axvline(
        KS_THRESHOLD,
        color="#A93131",
        linestyle="--",
        label=f"Порог D = {KS_THRESHOLD}",
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4,
    )

    ax.set_xlim(
        0,
        max(
            0.15,
            numeric["D"].max() * 1.3,
        ),
    )

    ax.set_title(
        "Изменение распределений числовых признаков"
    )

    ax.set_xlabel("Статистика Колмогорова–Смирнова")

    ax.grid(axis="x", alpha=0.2)

    ax.legend()

    fig.savefig(
        folder / "03_ks_statistics.png",
        dpi=160,
    )


# ============================================================
# 10. График популярности марок
# ============================================================

def plot_brands(brands, folder):

    top = brands.head(15).iloc[::-1]

    positions = np.arange(len(top))

    fig = Figure(
        figsize=(12, 8),
        layout="constrained",
    )

    ax = fig.subplots()

    ax.barh(
        positions - 0.2,
        top["Reference_percent"],
        height=0.4,
        label="Эталон",
        color="#176C86",
    )

    ax.barh(
        positions + 0.2,
        top["Current_percent"],
        height=0.4,
        label="Сравниваемая выборка",
        color="#E47731",
    )

    ax.set_yticks(
        positions,
        top.index.astype(str),
    )

    ax.set_xlabel("Доля объявлений, %")

    ax.set_title(
        "15 наиболее представленных марок"
    )

    ax.legend()

    ax.grid(axis="x", alpha=0.2)

    fig.savefig(
        folder / "04_brands.png",
        dpi=160,
    )


# ============================================================
# 11. Запуск эксперимента
# ============================================================

def run(scenario, run_id):

    if scenario not in {
        "control",
        "current",
        "synthetic",
    }:

        raise ValueError("Неизвестный эксперимент")

    if not run_id.isdigit():

        raise ValueError("Некорректный ID запуска")

    start_time = perf_counter()

    run_folder = REPORT_ROOT / run_id

    folder = run_folder / scenario

    control_path = (
        run_folder
        / "control"
        / "metrics.json"
    )

    if scenario != "control":

        if not control_path.exists():

            raise RuntimeError(
                "Сначала выполните контрольный эксперимент"
            )

        control = json.loads(
            control_path.read_text(encoding="utf-8")
        )

        if (
            control["scenario"] != "control"
            or control["run_id"] != run_id
            or control["protocol"] != PROTOCOL_VERSION
            or control["threshold_D"] != KS_THRESHOLD
            or control["threshold_p"] != P_VALUE_THRESHOLD
            or control["manifest_sha256"]
            != sha(DIR / "data_manifest.json")
            or control["drift_detected"]
        ):

            raise RuntimeError(
                "Контрольная проверка не пройдена "
                "или изменился протокол"
            )

    if (folder / "metrics.json").exists():

        raise FileExistsError(
            "Эксперимент уже завершён"
        )

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    print_header(
        f"AUTOVALUE AI — МОНИТОРИНГ ДРЕЙФА: {scenario}"
    )

    print(f"ID запуска: {run_id}")

    print(f"Версия протокола: {PROTOCOL_VERSION}")

    print(f"Порог D: {KS_THRESHOLD}")

    print(f"Порог p-value: {P_VALUE_THRESHOLD}")

    print("\n[1/7] Проверка исходных файлов...")

    verify_price_sources()

    print("Контрольные суммы проверены.")

    print("\n[2/7] Загрузка выборок...")

    ref_keys, reference = load_sample("reference")

    role = (
        "current"
        if scenario == "current"
        else "control"
    )

    cur_keys, current = load_sample(role)

    validate_ids(
        reference["id"],
        current["id"],
    )

    if scenario == "current":

        control_keys = pl.read_parquet(
            DIR / "control.parquet"
        )

        manifest = json.loads(
            (DIR / "data_manifest.json").read_text(
                encoding="utf-8"
            )
        )

        if (
            sha(DIR / "control.parquet")
            != manifest["files"]["control"]["sha256"]
        ):

            raise ValueError(
                "Изменена контрольная выборка"
            )

        validate_ids(
            control_keys["id"].to_numpy(),
            current["id"],
        )

    if scenario == "synthetic":

        print("\nИСКУССТВЕННЫЙ ДРЕЙФ")

        print(
            f"Увеличиваем пробег на "
            f"{MILEAGE_SHIFT:,} км"
        )

        current = simulate_mileage_drift(
            current
        )

    print("\n[3/7] Анализ числовых признаков...")

    numeric = analyze_numeric(
        reference,
        current,
    )

    print_header("ЧИСЛОВЫЕ ПРИЗНАКИ")

    print(
        numeric[
            [
                "feature",
                "reference_median",
                "current_median",
                "D",
                "p_value",
                "drift",
            ]
        ].to_string(index=False)
    )

    print("\n[4/7] Категориальные признаки...")

    categories = analyze_categories(
        reference,
        current,
    )

    print_header("КАТЕГОРИАЛЬНЫЕ ПРИЗНАКИ")

    print(
        categories.to_string(index=False)
    )

    brands = analyze_brands(
        reference,
        current,
    )

    print_header("ПОПУЛЯРНОСТЬ АВТОМОБИЛЬНЫХ МАРОК")

    print(
        brands.head(20).round(3).to_string()
    )

    ref_china = selected_chinese_brands(
        reference
    )

    cur_china = selected_chinese_brands(
        current
    )

    print(
        "\nДоля выбранных китайских марок"
    )

    print(f"Эталон: {ref_china:.2f}%")

    print(f"Текущая выборка: {cur_china:.2f}%")

    print(
        f"Изменение: "
        f"{cur_china - ref_china:+.2f} п. п."
    )

    print("\n[5/7] Отдельный анализ цен...")

    ref_price = load_prices(
        ref_keys,
        "reference",
    )

    cur_price = load_prices(
        cur_keys,
        role,
    )

    price = numeric_drift(
        ref_price,
        cur_price,
    )

    print_header("ЦЕНЫ ОБЪЯВЛЕНИЙ")

    print(
        f"Средняя цена эталона: "
        f"{price['reference_mean']:,.0f} ₽"
    )

    print(
        f"Средняя текущая цена: "
        f"{price['current_mean']:,.0f} ₽"
    )

    print(
        f"Медианная цена эталона: "
        f"{price['reference_median']:,.0f} ₽"
    )

    print(
        f"Медианная текущая цена: "
        f"{price['current_median']:,.0f} ₽"
    )

    print(f"KS D: {price['D']:.6f}")

    print(f"p-value: {price['p_value']:.6e}")

    print("\n[6/7] Построение графиков...")

    plot_ecdf(
        reference["km"],
        current["km"],
        f"Распределение пробега · {scenario}",
        "Пробег, км",
        folder / "01_mileage.png",
    )

    plot_ecdf(
        ref_price,
        cur_price,
        f"Распределение цен · {scenario}",
        "Цена объявления, ₽",
        folder / "02_prices.png",
    )

    plot_statistics(
        numeric,
        folder,
    )

    plot_brands(
        brands,
        folder,
    )

    plot_ecdf(
        reference["vehicle_age"],
        current["vehicle_age"],
        f"Распределение возраста · {scenario}",
        "Возраст автомобиля, лет",
        folder / "05_age.png",
    )

    print("\n[7/7] Формирование решения...")

    mileage = numeric.loc[
        numeric["feature"] == "km"
    ].iloc[0]

    detected = bool(
        mileage["drift"]
    )

    if detected:

        decision = "DRIFT_DETECTED"

    else:

        decision = "NO_DRIFT"

    if scenario == "synthetic":

        decision = (
            "SIMULATED_DRIFT_DETECTED"
            if detected
            else "SIMULATION_FAILED"
        )

    numeric.to_csv(
        folder / "numeric.csv",
        sep=";",
        decimal=",",
        index=False,
        encoding="utf-8-sig",
    )

    categories.to_csv(
        folder / "categories.csv",
        sep=";",
        decimal=",",
        index=False,
        encoding="utf-8-sig",
    )

    brands.to_csv(
        folder / "brands.csv",
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
    )

    metrics = {

        "run_id": run_id,

        "scenario": scenario,

        "protocol": PROTOCOL_VERSION,

        "timestamp": datetime.now().isoformat(),

        "manifest_sha256": sha(
            DIR / "data_manifest.json"
        ),

        "reference_rows": len(reference),

        "current_rows": len(current),

        "current_role": role,

        "synthetic": scenario == "synthetic",

        "mileage_shift": (
            MILEAGE_SHIFT
            if scenario == "synthetic"
            else 0
        ),

        "threshold_D": KS_THRESHOLD,

        "threshold_p": P_VALUE_THRESHOLD,

        "KS_statistic": float(mileage["D"]),

        "p_value": float(mileage["p_value"]),

        "drift_detected": detected,

        "decision": decision,

        "retraining_signal": (
            detected
            and scenario == "current"
        ),

        "price_analysis": price,

        "selected_chinese_brands": {

            "reference_percent": ref_china,

            "current_percent": cur_china,

            "change_pp": cur_china - ref_china,

        },

        "numeric": numeric.to_dict(
            orient="records"
        ),

        "categorical": categories.to_dict(
            orient="records"
        ),

        "versions": {

            "numpy": np.__version__,

            "pandas": pd.__version__,

            "polars": pl.__version__,

            "scipy": scipy.__version__,

        },

        "elapsed_seconds": (
            perf_counter() - start_time
        ),

    }

    print_header("РЕЗУЛЬТАТ МОНИТОРИНГА")

    print(f"Сценарий: {scenario}")

    print(f"KS D: {metrics['KS_statistic']:.6f}")

    print(f"p-value: {metrics['p_value']:.6e}")

    print(f"Дрейф обнаружен: {detected}")

    print(f"Решение: {decision}")

    print(
        f"Сигнал переобучения: "
        f"{metrics['retraining_signal']}"
    )

    print(
        f"Время выполнения: "
        f"{metrics['elapsed_seconds']:.2f} сек."
    )

    save_json(
        folder / "metrics.json",
        metrics,
    )

    print(f"Отчёт: {folder}")

    if scenario == "control" and detected:

        raise RuntimeError(
            "Ложное срабатывание на контроле. "
            "Необходимо проверить протокол."
        )

    if scenario == "synthetic" and not detected:

        raise RuntimeError(
            "Искусственный дрейф не обнаружен"
        )

    print_header("ЭКСПЕРИМЕНТ ЗАВЕРШЁН")


# ============================================================
# 12. Командная строка
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        required=True,
        choices=[
            "control",
            "current",
            "synthetic",
        ],
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    run(
        args.scenario,
        args.run_id,
    )


if __name__ == "__main__":

    main()