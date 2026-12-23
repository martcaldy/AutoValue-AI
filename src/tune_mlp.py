"""Сравнение трёх скоростей Adam на внутреннем временном разбиении."""
from datetime import datetime
import json
from time import perf_counter
import warnings

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import polars as pl

from src.train_mlp import (
    ROOT, build_mlp_model, load_features, load_training_targets, score, split_sample,
)

RATES = (0.001, 0.0005, 0.0001)
LIMIT = 80
REPORTS = ROOT / "docs/reports"
FIRST = REPORTS / "mlp_first/20261222_234611_071984"


def estimator(rate, epochs):
    return build_mlp_model(epochs).set_params(regressor__regressor__learning_rate_init=rate)


def trajectory(x, y, check, rate, epochs):
    """Один partial_fit на эпоху. Сентябрь не участвует в оценке параметров преобразований."""
    model = estimator(rate, epochs)
    prep = model.regressor["preprocessing"]
    network = model.regressor["regressor"]
    target = model.transformer
    z = target.fit_transform(y[:, None]).ravel()
    train_x = prep.fit_transform(x)
    sep_x = prep.transform(check)

    def predict(matrix):
        raw = network.predict(matrix)
        return target.inverse_transform(raw[:, None]).ravel()

    for epoch in range(1, epochs + 1):
        network.partial_fit(train_x, z)
        if len(network.loss_curve_) != epoch or not np.isfinite(network.loss_):
            raise ValueError("Нарушен порядок эпох или некорректна функция потерь")
        yield network.loss_, predict(train_x), predict(sep_x)


def choose(frame):
    eligible = frame[(frame.train_NonPositiveCount == 0) & (frame.sep_NonPositiveCount == 0)]
    if eligible.empty:
        raise ValueError("Нет допустимых прогнозов")
    return eligible.sort_values(["sep_MAE", "epoch", "rate"]).iloc[0].to_dict()


def plot(frame, best, folder):
    panels = [
        ("loss", "Функция потерь на обучении", 1),
        ("MAE", "Средняя абсолютная ошибка, тыс. ₽", 1000),
        ("MedAPE", "Медианная процентная ошибка, %", 1),
        ("HitRate_15", "Оценки в пределах ±15%, %", 1),
        ("Bias", "Среднее смещение, тыс. ₽", 1000),
        ("summary", "Лучшая MAE сентября, тыс. ₽", 1000),
    ]
    colors = ["#14649a", "#bf4b15", "#12806c"]
    labels = [str(r).replace(".", ",") for r in RATES]

    def draw(ax, key, title, scale):
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        if key == "summary":
            bars = ax.bar(labels, [b["sep_MAE"]/scale for b in best], color=colors, width=.55)
            ax.bar_label(bars, labels=[f"{b['sep_MAE']/scale:.1f} · эпоха {int(b['epoch'])}"
                                       for b in best], padding=4)
            ax.margins(y=.18)
            ax.set_xlabel("Начальная скорость обучения")
            return
        for rate, label, color, b in zip(RATES, labels, colors, best):
            part = frame[frame.rate == rate]
            col = "loss" if key == "loss" else "sep_" + key
            ax.plot(part.epoch, part[col]/scale, color=color, label=label)
            if key == "MAE":
                ax.plot(part.epoch, part.train_MAE/scale, "--", color=color, alpha=.65)
                ax.scatter(b["epoch"], b["sep_MAE"]/scale, color=color, edgecolor="white", zorder=4)
        if key == "Bias":
            ax.axhline(0, color="black", lw=.7)
        ax.legend(ncol=3, fontsize=9)
        ax.set_xlabel("Эпоха" + (" · пунктир — обучение, точки — минимумы сентября" if key == "MAE" else ""))

    fig = Figure(figsize=(16, 13), layout="constrained")
    fig.suptitle("AutoValue AI   /   Подбор MLP на 515 объявлениях сентября 2023", fontsize=18)
    for i, (ax, panel) in enumerate(zip(fig.subplots(3, 2).flat, panels), 1):
        draw(ax, *panel)
        single = Figure(figsize=(10, 5), layout="constrained")
        draw(single.subplots(), *panel)
        single.savefig(folder / f"{i}_{panel[0]}.png", dpi=150)
    fig.savefig(folder / "dashboard.png", dpi=135)


def main():
    started = perf_counter()
    keys, x = load_features("train_initial", 5000)
    (x, y), (check, actual) = split_sample(keys, x, load_training_targets(keys))
    previous = pl.read_parquet(FIRST / "september.parquet")
    np.testing.assert_array_equal(actual, previous["actual_price"].to_numpy())
    rows, predictions, seconds = [], [], {}
    for rate in RATES:
        start = perf_counter()
        for epoch, (loss, train, sep) in enumerate(trajectory(x, y, check, rate, LIMIT), 1):
            if rate == 0.001 and epoch == 20:
                delta = float(abs(sep - previous["predicted_price"].to_numpy()).max())
                if not delta <= .01:
                    raise ValueError(f"Расхождение с 8.2.3: {delta}")
            row = dict(rate=rate, epoch=epoch, loss=loss)
            for prefix, truth, pred in (("train", y, train), ("sep", actual, sep)):
                row.update({prefix+"_"+k: v for k, v in score(truth, pred).items()})
            rows.append(row)
            predictions.append(sep)
        seconds[str(rate)] = perf_counter() - start
        print(f"Adam {rate}: {LIMIT} эпох за {seconds[str(rate)]:.2f} с", flush=True)
    frame = pd.DataFrame(rows)
    best = [choose(frame[frame.rate == r]) for r in RATES]
    winner = choose(frame)
    epoch = int(winner["epoch"])
    rate = winner["rate"]
    model = estimator(rate, epoch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x, y)
    idx = RATES.index(rate) * LIMIT + epoch - 1
    reproduced = model.predict(check)
    np.testing.assert_allclose(reproduced, predictions[idx], rtol=0, atol=.01)
    folder = REPORTS / "mlp_tuning" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    frame.to_csv(folder / "epochs.csv", index=False, encoding="utf-8-sig", sep=";", decimal=",")
    np.savez_compressed(folder / "september.npz", actual=actual, predictions=predictions)
    plot(frame, best, folder)
    result = dict(best_by_rate=best, selected=winner, first_max_diff_rub=delta,
                  repeat_max_diff_rub=float(abs(reproduced - predictions[idx]).max()),
                  repeat_warnings=[str(w.message) for w in caught], seconds_by_rate=seconds,
                  total_seconds=perf_counter()-started, seed=42, first_run=FIRST.name)
    (folder / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                   allow_nan=False), encoding="utf8")
    print(folder)
    print(pd.DataFrame(best)[["rate", "epoch", "train_MAE", "sep_MAE", "sep_HitRate_15",
                              "sep_MedAPE", "sep_Bias"]].to_string(index=False))
    print("Выбрано", rate, epoch, "Максимальные расхождения", delta, result["repeat_max_diff_rub"])


if __name__ == "__main__":
    main()

