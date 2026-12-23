"""Диагностика MLP на 2023 год. python -m src.diagnose_mlp"""
from datetime import datetime
from time import perf_counter
import warnings
import json

import numpy as np
import pandas as pd
import polars as pl
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from src.splits import ROOT, load_features
from src.train_baseline import load_training_targets
from src.temporal_analysis import load_period_targets
from src.mlp import build_mlp_model

CODES = "ABCDEFGH"
SEEDS = (42, 17, 73)
LIMIT = 30


def candidate(code, seed, epochs):
    if code not in list(CODES):
        raise ValueError(code)
    i = CODES.index(code)
    model = build_mlp_model(epochs)
    model.regressor["regressor"].set_params(
        random_state=seed, shuffle=bool(i % 2),
        learning_rate_init=0.0005 if i % 4 < 2 else 0.0001)
    if i >= 4:
        columns = model.regressor["preprocessing"]["columns"]
        name, pipeline, fields = columns.transformers[0]
        columns.transformers[0] = (name, pipeline, [k for k in fields if k != "listing_year"])
    return model


class _Monitor(MLPRegressor):
    """Только диагностика scikit-learn 1.4.2. Наблюдение без изменения Adam."""
    def _update_no_improvement_count(self, *args, **kwargs):
        super()._update_no_improvement_count(*args, **kwargs)
        self.callback(self)


def observe(network, x, y, callback):
    net = _Monitor(**network.get_params())
    net.callback = callback
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Stochastic Optimizer: Maximum iterations",
                                category=ConvergenceWarning)
        net.fit(x, y)
    if net.n_iter_ != network.max_iter:
        raise RuntimeError("Неполный запуск")


def windows(month):
    for m in (7, 8, 9):
        yield m, month < m, month == m


def select(df):
    groups = df.groupby(["code","epoch"])
    if (not groups.size().eq(9).all() or df.duplicated(["code","epoch","month","seed"]).any()
            or not np.isfinite(df.mae).all()):
        raise ValueError("Неполные проверки")
    means = groups.agg(mae=("mae","mean"), worst=("mae","max"), sd=("mae","std"),
                       bias=("bias","mean"), hit=("hit","mean"), bad=("bad","sum")).reset_index()
    ranked = means[means.bad == 0].sort_values(["mae","worst","epoch","code"])
    if ranked.empty:
        raise ValueError("Нет подходящих моделей")
    return ranked.drop_duplicates("code").reset_index(drop=True)


def metrics(y, p):
    if not np.isfinite(p).all():
        raise ValueError("Неконечный прогноз")
    e = p-y
    return dict(mae=abs(e).mean(), bias=e.mean(), hit=100*(abs(e)<=.15*y).mean(),
                under=100*(e<0).mean(), bad=int((p<=0).sum()))


def series(x, y, check, actual, month, code, seed, epochs, record=()):
    model = candidate(code, seed, epochs)
    prep = model.regressor["preprocessing"]
    target = model.transformer
    a = prep.fit_transform(x)
    b = prep.transform(check)
    z = target.fit_transform(y[:, None]).ravel()
    shifted = None
    if record:
        shifted = prep.transform(check.with_columns((pl.col("listing_year")+2).alias("listing_year")))
    rows, saved = [], {}

    def step(net):
        def predict(matrix):
            return target.inverse_transform(net.predict(matrix)[:,None]).ravel()
        if record and net.n_iter_ not in record:
            rows.append(None)
            return
        p = predict(b)
        val = metrics(actual, p)
        train = metrics(y, predict(a))
        row = dict(code=code, seed=seed, month=month, size=len(y), width=a.shape[1],
                   epoch=net.n_iter_, loss=net.loss_, **val)
        row.update(train_mae=train["mae"], train_bias=train["bias"], train_under=train["under"],
                   bad=train["bad"]+val["bad"])
        if net.n_iter_ in record:
            diff = predict(shifted)-p
            row.update(year_delta=diff.mean(), year_abs=abs(diff).mean())
            saved[net.n_iter_] = p
        rows.append(row)
    observe(model.regressor["regressor"], a, z, step)
    if len(rows) != epochs:
        raise RuntimeError("Проверьте версию scikit-learn")
    return rows, saved


def main():
    start = perf_counter()
    folder = ROOT / "docs/reports/mlp_diagnosis" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    keys, x = load_features("train_initial", 5000)
    y = load_training_targets(keys)
    if not keys.equals(keys.sort("date","id")) or x["listing_year"].unique().to_list()!=[2023]:
        raise ValueError("Порядок или период обучения")
    months = keys["date"].dt.month().to_numpy()
    rows = []
    for month, train, check in windows(months):
        a, b = x.filter(train), x.filter(check)
        for code in CODES:
            for seed in SEEDS:
                part, _ = series(a, y[train], b, y[check], month, code, seed, LIMIT)
                rows.extend(part)
        print(month, len(a), len(b), round(perf_counter()-start,1), flush=True)
    df = pd.DataFrame(rows)
    ranked = select(df)
    winner = ranked.iloc[0].code
    best = dict(zip(ranked.code, ranked.epoch))
    df.to_csv(folder/"cv.csv",index=False)
    ranked.to_csv(folder/"ranking.csv",index=False)
    print(ranked.round(2).to_string(index=False), flush=True)

    # Контрольный месяц загружается после фиксации внутреннего выбора.
    ck, cx = load_features("control")
    oct_mask = ck["date"].dt.month()==10
    ck, cx = ck.filter(oct_mask), cx.filter(oct_mask)
    if ck["date"].min() <= keys["date"].max() or set(ck["id"]) & set(keys["id"]):
        raise ValueError("Пересечение окон")
    cy = load_period_targets(ck, "control")
    # В контрольных точках оцениваем полный октябрь.
    results, preds, checks = [], {}, []
    for size in (4485, 5000):
        a, target = x.head(size), y[:size]
        for code in CODES:
            epoch = best.get(code, 15)
            for seed in SEEDS:
                part, saved = series(a, target, cx, cy, 10, code, seed, max(15,epoch), {15,epoch})
                for step, pred in saved.items():
                    key = f"{code}_{size}_{seed}_{step}"
                    results.append(dict(**part[step-1], key=key, chosen=(step==epoch)))
                    preds[key] = pred
                if code == winner and size == 5000:
                    ref = candidate(code, seed, epoch)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        ref.fit(a,target)
                    diff = abs(ref.predict(cx)-saved[epoch]).max()
                    if not diff <= .01:
                        raise ValueError("Повтор fit не совпал")
                    checks.append(float(diff))
        print("October", size, len(cy), round(perf_counter()-start,1), flush=True)
    october = pd.DataFrame(results)
    october.to_csv(folder/"october.csv",index=False)
    np.savez(folder/"predictions.npz", actual=cy, **preds)
    original = october.query("code=='A' and seed==42 and size==5000 and epoch==15").iloc[0]
    np.testing.assert_allclose(original.train_mae,436198.773855,atol=.01,rtol=0)
    report = dict(winner=winner, epochs=int(best[winner]), seed_checks=checks,
                  october_rows=len(cy), original_train_mae=original.train_mae,
                  seconds=perf_counter()-start)
    (folder/"summary.json").write_text(json.dumps(report,indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

