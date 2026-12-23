"""
AutoValue AI.

Предварительное планирование A/B-теста.
Версия протокола 12.1.1.
"""

import argparse
import base64
import hashlib
import json

from datetime import datetime, timezone

from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from matplotlib.figure import Figure

from scipy.stats import norm

from src.ab_statistics import (
    conservative_sample_size,
    baseline_sample_size,
    experiment_duration,
    estimate_power,
    conservative_power,
    calculate_hit_rate,
)


# ============================================================
# 1. Основная конфигурация
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROTOCOL = "12.1.1"

EXPERIMENT_ID = "car-ab-v1"

BASELINE_RUN = "run_20261223_114036_706629"

RETRAINING_RUN = "20261223123830"

ALPHA = 0.05

POWER = 0.80

MDE = 0.05

TOLERANCE = 0.15

PLANNED_PER_GROUP = 1600

DAILY_TRAFFIC = 400

BLOCK_SIZE = 20

SEED = 42


CONFIG = ROOT / "config"

PLAN_PATH = CONFIG / "ab_plan.json"

HASH_PATH = CONFIG / "ab_plan.sha256"

REPORT = (
    ROOT
    / "docs"
    / "reports"
    / "ab_planning"
)


# ============================================================
# 2. Вспомогательные функции
# ============================================================

def header(text):

    print()
    print("=" * 75)
    print(text)
    print("=" * 75)


def sha256(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def encode_image(path):

    return base64.b64encode(
        path.read_bytes()
    ).decode("ascii")


# ============================================================
# 3. Проверка зарегистрированных моделей
# ============================================================

def load_registry_snapshot():

    path = (

        ROOT

        / "docs"

        / "reports"

        / "registry"

        / "verification.json"

    )

    registry = read_json(path)

    models = registry["models"]

    expected = {

        "A": {

            "version": "1",

            "stage": "Production",

            "source_run": BASELINE_RUN,

        },

        "B": {

            "version": "2",

            "stage": "Staging",

            "source_run": RETRAINING_RUN,

        },

    }

    for role, conditions in expected.items():

        model = models[role]

        if model["registered_model"] != "car-price-rub":

            raise ValueError(
                "Неизвестная зарегистрированная модель"
            )

        for key, value in conditions.items():

            if model[key] != value:

                raise ValueError(
                    f"Несоответствие модели {role}: {key}"
                )

        if model["checked_rows"] != 207195:

            raise ValueError(
                "Не подтверждена полная проверка модели"
            )

        if not 0 <= model["max_reload_diff_rub"] <= 0.01:

            raise ValueError(
                "Слишком большое расхождение прогнозов"
            )

    return registry, sha256(path)


# ============================================================
# 4. Измерение исходной доли модели A
# ============================================================

def calculate_baseline(registry):

    metrics_path = (

        ROOT

        / "docs"

        / "reports"

        / "pycaret"

        / BASELINE_RUN

        / "metrics.json"

    )

    predictions_path = (

        ROOT

        / "artifacts"

        / "pycaret"

        / BASELINE_RUN

        / "predictions.parquet"

    )

    info = read_json(metrics_path)

    if (

        info["winner"] != "MLP_F"

        or info["run"] != BASELINE_RUN

    ):

        raise ValueError(
            "Некорректная исходная модель"
        )

    if (

        sha256(predictions_path)

        != info["predictions_sha256"]

    ):

        raise ValueError(
            "Нарушена целостность прогнозов"
        )

    if (

        info["model_sha256"]

        != registry["models"]["A"]["source_sha256"]

    ):

        raise ValueError(
            "Модель A не соответствует Registry"
        )

    data = pd.read_parquet(

        predictions_path,

        columns=[

            "id",

            "actual",

            "MLP_F",

        ],

    )

    if (

        len(data) != 207195

        or data["id"].isna().any()

        or not data["id"].is_unique

    ):

        raise ValueError(
            "Некорректная валидационная выборка"
        )

    actual = data["actual"].to_numpy()

    predicted = data["MLP_F"].to_numpy()

    baseline = calculate_hit_rate(

        actual,

        predicted,

        TOLERANCE,

    )

    success_count = int(

        np.count_nonzero(

            np.abs(predicted - actual)

            <= TOLERANCE * actual

        )

    )

    expected_rate = (

        registry["models"]["A"]["HitRate_15"]

        / 100

    )

    if not np.isclose(

        baseline,

        expected_rate,

        rtol=1e-10,

        atol=1e-12,

    ):

        raise ValueError(
            "Исходная доля отличается от Registry"
        )

    return {

        "rate": baseline,

        "success_count": success_count,

        "total": len(data),

        "predictions_sha256":
            info["predictions_sha256"],

        "period_start": "2025-01-01",

        "period_end": "2025-02-28",

    }


# ============================================================
# 5. Формирование плана эксперимента
# ============================================================

def build_plan():

    header("ПРОВЕРКА ИСХОДНЫХ ДАННЫХ")

    registry, registry_hash = (
        load_registry_snapshot()
    )

    baseline_info = calculate_baseline(
        registry
    )

    baseline = baseline_info["rate"]

    expected = baseline + MDE

    print(
        f"Количество автомобилей: "
        f"{baseline_info['total']:,}"
    )

    print(
        f"Успешных прогнозов: "
        f"{baseline_info['success_count']:,}"
    )

    print(
        f"Исходная доля модели A: "
        f"{baseline:.4%}"
    )

    print(
        f"Плановая доля модели B: "
        f"{expected:.4%}"
    )

    n_baseline = baseline_sample_size(

        baseline=baseline,

        mde=MDE,

        alpha=ALPHA,

        power=POWER,

    )

    n_conservative = conservative_sample_size(

        mde=MDE,

        alpha=ALPHA,

        power=POWER,

    )

    minimum = max(

        n_baseline,

        n_conservative,

    )

    total = PLANNED_PER_GROUP * 2

    if PLANNED_PER_GROUP < minimum:

        raise ValueError(
            "Недостаточный размер выборки"
        )

    if total % BLOCK_SIZE != 0:

        raise ValueError(
            "Неполные блоки рандомизации"
        )

    duration = experiment_duration(

        total_sample=total,

        daily_traffic=DAILY_TRAFFIC,

    )

    estimated = estimate_power(

        baseline=baseline,

        mde=MDE,

        n_per_group=PLANNED_PER_GROUP,

        alpha=ALPHA,

    )

    conservative = conservative_power(

        n_per_group=PLANNED_PER_GROUP,

        mde=MDE,

        alpha=ALPHA,

    )

    if min(estimated, conservative) < POWER:

        raise ValueError(
            "Плановая мощность недостаточна"
        )

    models = {}

    for role in ["A", "B"]:

        model = registry["models"][role]

        models[role] = {

            "registered_model":
                model["registered_model"],

            "version": model["version"],

            "stage": model["stage"],

            "run_id": model["run_id"],

            "source_run": model["source_run"],

            "source_sha256":
                model["source_sha256"],

            "model_uri": model["model_uri"],

        }

    return {

        "protocol": PROTOCOL,

        "experiment_id": EXPERIMENT_ID,

        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "status": "PLANNED",

        "design": "two_independent_proportions",

        "unit": "unique_listing",

        "models": models,

        "registry_snapshot_sha256":
            registry_hash,

        "baseline": baseline_info,

        "metric": {

            "name": "HitRate_15",

            "tolerance": TOLERANCE,

            "formula":
                "abs(prediction-actual_price)<=0.15*actual_price",

            "reaction": "simulated",

            "actual_price_source":
                "historical_listing",

        },

        "hypotheses": {

            "H0": "pA = pB",

            "H1": "pA != pB",

        },

        "statistics": {

            "alpha": ALPHA,

            "target_power": POWER,

            "confidence_level": 1 - ALPHA,

            "mde_absolute": MDE,

            "expected_rate_b": expected,

            "z_alpha": float(
                norm.ppf(1 - ALPHA / 2)
            ),

            "z_power": float(
                norm.ppf(POWER)
            ),

            "sample_per_group_baseline":
                n_baseline,

            "sample_per_group_conservative":
                n_conservative,

            "planned_per_group":
                PLANNED_PER_GROUP,

            "planned_total": total,

            "reserve_per_group":
                PLANNED_PER_GROUP - minimum,

            "estimated_power_baseline":
                estimated,

            "estimated_power_conservative":
                conservative,

            "method":
                "two_sided_pooled_z_test",

            "rare_event_fallback":
                "two_sided_fisher_exact",

            "rare_event_threshold": 5,

            "confidence_interval":
                "newcombe_wilson",

        },

        "traffic": {

            "share_a": 0.5,

            "share_b": 0.5,

            "daily_traffic": DAILY_TRAFFIC,

            "duration_days": duration,

            "block_size": BLOCK_SIZE,

            "random_seed": SEED,

            "source_role": "ab_test",

            "historical_period": "2025-05",

            "simulated_start":
                "2025-05-01T00:00:00+05:00",

            "simulated_end_exclusive":
                "2025-05-09T00:00:00+05:00",

            "accelerated_replay": True,

        },

        "decision": {

            "single_final_analysis": True,

            "allow_intermediate_testing": False,

            "require_complete_labels": True,

            "require_unique_ids": True,

            "require_version_match": True,

            "promote_if":
                "p_value < 0.05 and rate_b > rate_a",

            "otherwise": "KEEP_A",

        },

        "environment": {

            "numpy": np.__version__,

            "pandas": pd.__version__,

            "scipy": scipy.__version__,

        },

    }


# ============================================================
# 6. Таблица чувствительности
# ============================================================

def sensitivity_table(plan):

    rows = []

    baseline = plan["baseline"]["rate"]

    for effect_pp in range(1, 11):

        effect = effect_pp / 100

        n1 = baseline_sample_size(

            baseline,

            effect,

            ALPHA,

            POWER,

        )

        n2 = conservative_sample_size(

            effect,

            ALPHA,

            POWER,

        )

        rows.append({

            "MDE_pp": effect_pp,

            "Baseline_per_group": n1,

            "Conservative_per_group": n2,

            "Total": n2 * 2,

            "Days": experiment_duration(

                n2 * 2,

                DAILY_TRAFFIC,

            ),

        })

    return pd.DataFrame(rows)


# ============================================================
# 7. Таблица продолжительности
# ============================================================

def duration_table(plan):

    rows = []

    total = plan["statistics"]["planned_total"]

    for traffic in [

        50,

        100,

        200,

        300,

        400,

        500,

        800,

        1000,

        1600,

        3200,

    ]:

        rows.append({

            "Daily_traffic": traffic,

            "Duration_days": experiment_duration(

                total,

                traffic,

            ),

        })

    return pd.DataFrame(rows)


# ============================================================
# 8. Построение графиков
# ============================================================

def build_figures(
    plan,
    sensitivity,
    duration,
):

    stats = plan["statistics"]

    baseline = plan["baseline"]["rate"]

    # График 1. Размер выборки.

    fig = Figure(

        figsize=(12, 6),

        layout="constrained",

    )

    ax = fig.subplots()

    ax.plot(

        sensitivity["MDE_pp"],

        sensitivity["Baseline_per_group"],

        marker="o",

        linewidth=2.5,

        color="#1478A6",

        label="По исходной доле модели A",

    )

    ax.plot(

        sensitivity["MDE_pp"],

        sensitivity["Conservative_per_group"],

        marker="o",

        linewidth=2.5,

        color="#D97832",

        label="Консервативная оценка",

    )

    ax.axhline(

        PLANNED_PER_GROUP,

        linestyle="--",

        color="#16805E",

        label="План — 1 600 на группу",

    )

    ax.axvline(

        MDE * 100,

        linestyle=":",

        color="#505050",

        label="Выбранный MDE — 5 п. п.",

    )

    ax.set_yscale("log")

    ax.set_xticks(range(1, 11))

    ax.set_xlabel(
        "Минимальный обнаруживаемый эффект, п. п."
    )

    ax.set_ylabel(
        "Количество наблюдений на группу, логарифмическая шкала"
    )

    ax.set_title(
        "Зависимость размера выборки от MDE",
        fontsize=16,
    )

    ax.grid(
        alpha=0.25,
        which="both",
    )

    ax.legend()

    fig.savefig(

        REPORT / "01_sample_size.png",

        dpi=160,

    )

    # График 2. Длительность.

    fig = Figure(

        figsize=(12, 6),

        layout="constrained",

    )

    ax = fig.subplots()

    colors = [

        "#16805E"

        if value == DAILY_TRAFFIC

        else "#1478A6"

        for value in duration["Daily_traffic"]

    ]

    bars = ax.bar(

        duration["Daily_traffic"].astype(str),

        duration["Duration_days"],

        color=colors,

    )

    ax.bar_label(
        bars,
        padding=4,
    )

    ax.margins(y=0.15)

    ax.set_xlabel(
        "Уникальных заявок в сутки"
    )

    ax.set_ylabel(
        "Продолжительность, суток"
    )

    ax.set_title(
        "Продолжительность A/B-теста для 3 200 наблюдений",
        fontsize=16,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.savefig(

        REPORT / "02_duration.png",

        dpi=160,

    )

    # График 3. Мощность.

    sizes = list(
        range(100, 3001, 25)
    )

    baseline_powers = [

        estimate_power(

            baseline,

            MDE,

            size,

            ALPHA,

        ) * 100

        for size in sizes

    ]

    conservative_powers = [

        conservative_power(

            size,

            MDE,

            ALPHA,

        ) * 100

        for size in sizes

    ]

    fig = Figure(

        figsize=(12, 6),

        layout="constrained",

    )

    ax = fig.subplots()

    ax.plot(

        sizes,

        baseline_powers,

        linewidth=2.5,

        color="#1478A6",

        label="По исходной доле модели A",

    )

    ax.plot(

        sizes,

        conservative_powers,

        linewidth=2.5,

        color="#D97832",

        label="При максимальной дисперсии",

    )

    ax.axhline(

        POWER * 100,

        linestyle="--",

        color="#A93131",

        label="Требуемая мощность 80%",

    )

    ax.axvline(

        PLANNED_PER_GROUP,

        linestyle="--",

        color="#16805E",

        label="План — 1 600 наблюдений",

    )

    ax.scatter(

        [PLANNED_PER_GROUP],

        [
            stats[
                "estimated_power_conservative"
            ] * 100
        ],

        color="#16805E",

        s=90,

        zorder=5,

    )

    ax.set_ylim(0, 105)

    ax.set_xlabel(
        "Количество наблюдений в каждой группе"
    )

    ax.set_ylabel(
        "Приближённая мощность, %"
    )

    ax.set_title(
        "Статистическая мощность A/B-теста при MDE 5 п. п.",
        fontsize=16,
    )

    ax.grid(alpha=0.25)

    ax.legend()

    fig.savefig(

        REPORT / "03_power.png",

        dpi=160,

    )


# ============================================================
# 9. Создание HTML-отчёта
# ============================================================

def build_html(
    plan,
    sensitivity,
    duration,
    plan_hash,
):

    stats = plan["statistics"]

    traffic = plan["traffic"]

    baseline = plan["baseline"]["rate"]

    images = {

        name: encode_image(
            REPORT / name
        )

        for name in [

            "01_sample_size.png",

            "02_duration.png",

            "03_power.png",

        ]

    }

    sensitivity_html = (

        sensitivity.rename(columns={

            "MDE_pp": "MDE, п. п.",

            "Baseline_per_group":
                "По исходной доле",

            "Conservative_per_group":
                "Консервативно",

            "Total": "Всего",

            "Days": "Суток",

        })

        .to_html(
            index=False,
            border=0,
        )

    )

    duration_html = (

        duration.rename(columns={

            "Daily_traffic":
                "Заявок в сутки",

            "Duration_days":
                "Продолжительность, суток",

        })

        .to_html(
            index=False,
            border=0,
        )

    )

    html = f"""
<!DOCTYPE html>

<html lang="ru">

<head>

<meta charset="UTF-8">

<meta name="viewport"
      content="width=device-width, initial-scale=1">

<title>
AutoValue AI — планирование A/B-теста
</title>

<style>

body {{
    margin: 0;
    background: #eef3f8;
    font-family: Segoe UI, Arial, sans-serif;
    color: #18344c;
    line-height: 1.6;
}}

main {{
    max-width: 1150px;
    margin: 30px auto;
    background: white;
    padding: 35px;
    border-top: 7px solid #087b76;
    border-radius: 12px;
}}

h1 {{
    font-size: 32px;
    line-height: 1.25;
}}

h2 {{
    margin-top: 35px;
    color: #087b76;
}}

.cards {{
    display: grid;
    grid-template-columns: repeat(
        auto-fit, minmax(170px, 1fr)
    );
    gap: 15px;
}}

.card {{
    padding: 18px;
    background: #eef6f8;
    border-radius: 10px;
}}

.value {{
    display: block;
    font-size: 29px;
    font-weight: bold;
    color: #087b76;
}}

table {{
    border-collapse: collapse;
    width: 100%;
    margin: 18px 0;
}}

th {{
    background: #18344c;
    color: white;
}}

th, td {{
    padding: 12px;
    text-align: center;
    border-bottom: 1px solid #dae3eb;
}}

tr:nth-child(even) {{
    background: #f1f6f9;
}}

img {{
    width: 100%;
    height: auto;
}}

.success {{
    background: #e3f5ec;
    border-left: 5px solid #16805e;
    padding: 18px;
    margin: 25px 0;
}}

.note {{
    background: #fff4e5;
    border-left: 5px solid #d97832;
    padding: 18px;
    margin: 25px 0;
}}

code {{
    overflow-wrap: anywhere;
}}

small {{
    color: #526d81;
}}

@media print {{

    body {{
        background: white;
    }}

    main {{
        margin: 0;
        padding: 10px;
    }}

    img, table, .cards {{
        break-inside: avoid;
    }}

}}

</style>

</head>

<body>

<main>

<small>
AUTOVALUE AI · STATISTICAL PLANNING · {PROTOCOL}
</small>

<h1>Предварительный расчёт A/B-теста</h1>

<p>
Сравнение двух версий нейронной сети оценки
стоимости автомобилей российского вторичного рынка.
</p>

<div class="cards">

<div class="card">
Исходная успешность
<span class="value">{baseline:.2%}</span>
</div>

<div class="card">
Минимальный эффект
<span class="value">{MDE * 100:.0f} п. п.</span>
</div>

<div class="card">
Мощность
<span class="value">{POWER:.0%}</span>
</div>

<div class="card">
Уровень значимости
<span class="value">{ALPHA:.0%}</span>
</div>

</div>

<h2>01. Сравниваемые модели</h2>

<table>

<tr>
<th>Группа</th>
<th>Версия</th>
<th>Стадия</th>
<th>Обучающие данные</th>
</tr>

<tr>
<td>A</td>
<td>1</td>
<td>Production</td>
<td>Январь–сентябрь 2023</td>
</tr>

<tr>
<td>B</td>
<td>2</td>
<td>Staging</td>
<td>Январь–декабрь 2024</td>
</tr>

</table>

<h2>02. Основная метрика</h2>

<p>
Доля прогнозов с абсолютной относительной ошибкой
не более 15% от цены объявления.
</p>

<p>
Модель A успешно оценила
{plan["baseline"]["success_count"]:,}
из {plan["baseline"]["total"]:,}
автомобилей валидационной выборки.
</p>

<p>
При планируемом улучшении на пять процентных пунктов
доля успешных оценок составит
{stats["expected_rate_b"]:.2%}.
</p>

<h2>03. Статистические гипотезы</h2>

<p><b>H₀</b> — pA = pB.</p>

<p><b>H₁</b> — pA ≠ pB.</p>

<p>
Планируется двусторонний статистический тест двух
независимых долей.
</p>

<h2>04. Необходимый размер выборки</h2>

<table>

<tr>
<th>Метод</th>
<th>На группу</th>
<th>Всего</th>
</tr>

<tr>
<td>По исходной доле</td>
<td>{stats["sample_per_group_baseline"]:,}</td>
<td>{2 * stats["sample_per_group_baseline"]:,}</td>
</tr>

<tr>
<td>Консервативная оценка</td>
<td>{stats["sample_per_group_conservative"]:,}</td>
<td>{2 * stats["sample_per_group_conservative"]:,}</td>
</tr>

<tr>
<td><b>Утверждаемый план</b></td>
<td><b>{PLANNED_PER_GROUP:,}</b></td>
<td><b>{stats["planned_total"]:,}</b></td>
</tr>

</table>

<div class="success">

<b>Запланированная выборка достаточна
по выбранному нормальному приближению.</b>

<p>
Запас составляет
{stats["reserve_per_group"]}
наблюдений на каждую группу.
</p>

</div>

<h2>05. Анализ чувствительности</h2>

<img
    alt="Зависимость размера выборки от MDE"
    src="data:image/png;base64,{images['01_sample_size.png']}"
>

{sensitivity_html}

<h2>06. Продолжительность эксперимента</h2>

<div class="cards">

<div class="card">
Общий размер
<span class="value">
{stats["planned_total"]:,}
</span>
</div>

<div class="card">
Заявок в сутки
<span class="value">
{traffic["daily_traffic"]}
</span>
</div>

<div class="card">
Моделируемых суток
<span class="value">
{traffic["duration_days"]}
</span>
</div>

</div>

<img
    alt="Продолжительность эксперимента"
    src="data:image/png;base64,{images['02_duration.png']}"
>

{duration_html}

<h2>07. Статистическая мощность</h2>

<p>
При исходной доле успешных прогнозов приближённая
мощность составит
<b>{stats["estimated_power_baseline"]:.2%}</b>.
</p>

<p>
При максимальной дисперсии бинарного результата
оценка мощности составляет
<b>{stats["estimated_power_conservative"]:.2%}</b>.
</p>

<img
    alt="Статистическая мощность"
    src="data:image/png;base64,{images['03_power.png']}"
>

<h2>08. Правило принятия решения</h2>

<p>
Новая модель допускается к выпуску при положительном
эффекте, p-value меньше 0,05 и успешном прохождении
проверок целостности эксперимента.
</p>

<p>
В остальных случаях действующая модель сохраняет
стадию Production.
</p>

<div class="note">

<b>Ограничения исследования</b>

<p>
Приведён предварительный статистический расчёт.
Результаты основного A/B-теста ещё не получены.
</p>

<p>
Трафик моделируется. Используются исторические цены
объявлений. Реакция пользователя определяется
расчётным правилом. Поток 400 заявок в сутки
является учебным предположением.
</p>

<p>
Расчёт предполагает независимость уникальных наблюдений.
</p>

</div>

<h2>09. Воспроизводимость</h2>

<p>Идентификатор эксперимента — {EXPERIMENT_ID}.</p>

<p>Версия протокола — {PROTOCOL}.</p>

<p>Дата формирования — {plan["created_at_utc"]}.</p>

<p>SHA-256 предварительного плана</p>

<code>{plan_hash}</code>

</main>

</body>

</html>
"""

    (REPORT / "report.html").write_text(

        html,

        encoding="utf-8",

    )


# ============================================================
# 10. Сохранение утверждённого плана
# ============================================================

def freeze_plan(plan):

    CONFIG.mkdir(
        parents=True,
        exist_ok=True,
    )

    if PLAN_PATH.exists() or HASH_PATH.exists():

        raise FileExistsError(

            "План уже существует. "
            "Повторная запись запрещена. "
            "Используйте --verify."

        )

    content = json.dumps(

        plan,

        ensure_ascii=False,

        indent=4,

        allow_nan=False,

        sort_keys=True,

    ) + "\n"

    with PLAN_PATH.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as file:

        file.write(content)

    checksum = sha256(
        PLAN_PATH
    )

    with HASH_PATH.open(
        "x",
        encoding="ascii",
    ) as file:

        file.write(
            checksum + "\n"
        )

    return checksum


def verify_plan():

    if not PLAN_PATH.exists() or not HASH_PATH.exists():

        raise FileNotFoundError(
            "Файлы плана отсутствуют"
        )

    expected = HASH_PATH.read_text(
        encoding="ascii"
    ).strip()

    actual = sha256(
        PLAN_PATH
    )

    if actual != expected:

        raise ValueError(
            "Нарушена контрольная сумма плана"
        )

    plan = read_json(
        PLAN_PATH
    )

    if (

        plan["protocol"] != PROTOCOL

        or plan["experiment_id"] != EXPERIMENT_ID

    ):

        raise ValueError(
            "Неизвестная версия протокола"
        )

    recalculated = build_plan()

    original = dict(plan)

    original.pop("created_at_utc")

    recalculated.pop("created_at_utc")

    if original != recalculated:

        raise ValueError(
            "Параметры или исходные результаты изменились"
        )

    print()

    print("Контрольная сумма совпадает.")

    print("Расчёты воспроизводятся.")

    print(f"SHA-256: {actual}")

    return plan, actual


# ============================================================
# 11. Вывод результатов
# ============================================================

def display_results(plan):

    stats = plan["statistics"]

    traffic = plan["traffic"]

    header("ПАРАМЕТРЫ A/B-ТЕСТА")

    print(f"Эксперимент: {plan['experiment_id']}")

    print(
        f"Исходная успешность: "
        f"{plan['baseline']['rate']:.4%}"
    )

    print(
        f"Ожидаемая успешность: "
        f"{stats['expected_rate_b']:.4%}"
    )

    print(
        f"MDE: "
        f"{stats['mde_absolute'] * 100:.2f} п. п."
    )

    print(
        f"Уровень значимости: "
        f"{stats['alpha']:.2%}"
    )

    print(
        f"Мощность: "
        f"{stats['target_power']:.2%}"
    )

    print(
        f"Z-alpha: "
        f"{stats['z_alpha']:.6f}"
    )

    print(
        f"Z-power: "
        f"{stats['z_power']:.6f}"
    )

    header("РАЗМЕР ВЫБОРКИ")

    print(
        "Расчёт по исходной доле:",
        stats["sample_per_group_baseline"],
    )

    print(
        "Консервативный расчёт:",
        stats["sample_per_group_conservative"],
    )

    print(
        "Запланировано на группу:",
        stats["planned_per_group"],
    )

    print(
        "Запланировано всего:",
        stats["planned_total"],
    )

    print(
        "Запас на группу:",
        stats["reserve_per_group"],
    )

    header("ПРОДОЛЖИТЕЛЬНОСТЬ")

    print(
        "Заявок в сутки:",
        traffic["daily_traffic"],
    )

    print(
        "Количество суток:",
        traffic["duration_days"],
    )

    header("ПРОВЕРКА МОЩНОСТИ")

    print(

        f"По исходной доле: "
        f"{stats['estimated_power_baseline']:.4%}"

    )

    print(

        f"Консервативная оценка: "
        f"{stats['estimated_power_conservative']:.4%}"

    )


# ============================================================
# 12. Запуск программы
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--preview",
        action="store_true",
    )

    group.add_argument(
        "--freeze",
        action="store_true",
    )

    group.add_argument(
        "--verify",
        action="store_true",
    )

    args = parser.parse_args()

    header(
        "AUTOVALUE AI — ПЛАНИРОВАНИЕ A/B-ТЕСТА"
    )

    if args.verify:

        plan, checksum = verify_plan()

        display_results(plan)

        return

    plan = build_plan()

    display_results(plan)

    sensitivity = sensitivity_table(plan)

    duration = duration_table(plan)

    header("ЗАВИСИМОСТЬ ВЫБОРКИ ОТ MDE")

    print(
        sensitivity.to_string(index=False)
    )

    header("ЗАВИСИМОСТЬ ДЛИТЕЛЬНОСТИ ОТ ТРАФИКА")

    print(
        duration.to_string(index=False)
    )

    if args.preview:

        print()

        print(
            "Предварительный расчёт завершён."
        )

        print(
            "Файл утверждённого плана не создан."
        )

        return

    if args.freeze:

        REPORT.mkdir(
            parents=True,
            exist_ok=True,
        )

        if PLAN_PATH.exists() or HASH_PATH.exists():

            raise FileExistsError(
                "План уже зафиксирован"
            )

        print("\nПостроение графиков...")

        build_figures(
            plan,
            sensitivity,
            duration,
        )

        sensitivity.to_csv(

            REPORT / "sample_sizes.csv",

            index=False,

            sep=";",

            encoding="utf-8-sig",

        )

        duration.to_csv(

            REPORT / "duration.csv",

            index=False,

            sep=";",

            encoding="utf-8-sig",

        )

        checksum = freeze_plan(plan)

        build_html(

            plan,

            sensitivity,

            duration,

            checksum,

        )

        header("ПЛАН A/B-ТЕСТА ЗАФИКСИРОВАН")

        print(f"План: {PLAN_PATH}")

        print(f"SHA-256: {checksum}")

        print(f"Отчёт: {REPORT / 'report.html'}")

        print()

        print(
            "Закрытый резерв A/B не использовался."
        )


if __name__ == "__main__":

    main()