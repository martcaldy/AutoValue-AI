"""Chronological AutoValue comparison. Run in the isolated PyCaret environment."""
import argparse
from datetime import datetime
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator
from threadpoolctl import threadpool_limits

from src.learning_curve_data import load_curve_features
from src.persistence import validation, write_json, digest
from src.splits import ROOT, MODEL, sha
from src.train_baseline import load_training_targets
from src.train_mlp import score


class CalendarCV(BaseCrossValidator):
    def __init__(self, months):
        self.months = np.asarray(months)
        if (set(self.months) != set(range(1, 9)) or
                np.any(np.diff(self.months.astype(int)) < 0)):
            raise ValueError("Expected ordered January to August")

    def get_n_splits(self, X=None, y=None, groups=None):
        return 2

    def split(self, X, y=None, groups=None):
        if len(X) != len(self.months):
            raise ValueError("Calendar length mismatch")
        for end in (4, 6):
            yield (np.flatnonzero(self.months <= end),
                   np.flatnonzero((self.months > end) & (self.months <= end + 2)))


def eligible(pred, size):
    a = np.asarray(pred)
    return a.shape == (size,) and np.isfinite(a).all() and (a > 0).all()


def select_best(rows):
    valid = [(m["MAE"], name) for name, m in rows.items() if np.isfinite(m["MAE"])]
    if not valid:
        raise ValueError("No eligible model")
    return min(valid)[1]


def forecast(exp, model, x):
    return np.concatenate([
        exp.predict_model(model, data=x.iloc[i:i+10000].copy(), verbose=False,
                          round=10)["prediction_label"].to_numpy(dtype=float)
        for i in range(0, len(x), 10000)])


def run(pilot, report):
    from pycaret.regression import RegressionExperiment
    from src.pycaret_candidates import candidates
    size = 5000 if pilot else 100000
    keys, x = load_curve_features(size)
    data = x.to_pandas()
    dates = pd.to_datetime(keys["date"].to_numpy())
    if (not dates.is_monotonic_increasing or set(dates.year) != {2023} or
            dates.month.max() != 9 or list(data.columns) != list(MODEL)):
        raise ValueError("Unexpected training schema or dates")
    data["price"] = np.asarray(load_training_targets(keys)).reshape(-1)
    train = data.loc[dates.month < 9].copy()
    hold = data.loc[dates.month == 9].copy()
    cv = CalendarCV(dates.month[:len(train)])
    folds = []
    for a, b in cv.split(train):
        folds.append(dict(train=len(a), test=len(b), last_train=str(dates[a[-1]].date()),
                          first_test=str(dates[b[0]].date()), last_test=str(dates[b[-1]].date())))
    print("Time splits", folds, "September", len(hold))
    exp = RegressionExperiment()
    exp.setup(data=train.copy(), test_data=hold.copy(), target="price", preprocess=False,
              fold_strategy=cv, data_split_shuffle=False, fold_shuffle=False, session_id=42,
              n_jobs=1, html=False, verbose=False, system_log=False, memory=False)
    for part, expected in (("train", train), ("test", hold)):
        actual = exp.get_config("X_" + part)
        if not actual.index.equals(expected.index) or list(actual.columns) != list(MODEL):
            raise ValueError("PyCaret changed sample order or schema")
    pool = candidates()
    names = [type(m).__name__ for m in pool]
    print("compare_models", names)
    ranked = exp.compare_models(include=pool, fold=cv, n_select=3, sort="MAE",
                                errors="raise", verbose=False, round=6)
    table = exp.pull().copy()
    print(table.to_string())
    models = {type(m).__name__: m for m in ranked}
    if (set(models) != set(names) or len(table) != 3 or
            not np.isfinite(table.MAE).all() or (table.MAE <= 0).any()):
        raise ValueError("Incomplete comparison")
    table["Candidate"] = [names[int(i)] for i in table.index]
    if list(table["Candidate"]) != list(models):
        raise ValueError("Unexpected PyCaret ranking")
    table.to_csv(report / "cv.csv", index=False)
    september = {}
    for name, model in models.items():
        values = forecast(exp, model, hold.drop(columns="price"))
        if not eligible(values, len(hold)):
            raise ValueError("Invalid September forecasts for " + name)
        september[name] = score(hold.price.to_numpy(), values)
    info = dict(run=report.name, pilot=pilot, training_rows=size, folds=folds,
                september=september, versions={k: version(k) for k in
                ("pycaret", "scikit-learn", "lightgbm", "joblib", "numpy", "pandas")},
                lock_sha256=sha(ROOT / "requirements-pycaret.lock"))
    write_json(report / "internal.json", info)
    if pilot:
        print("Pilot passed")
        return
    final = {}
    for name, model in models.items():
        print("finalize_model", name)
        final[name] = exp.finalize_model(model, model_only=True)
        scaler = final[name].regressor_["preprocessing"]["columns"].named_transformers_["numeric"]["scaler"]
        if not np.all(scaler.n_samples_seen_ == size):
            raise ValueError("Incomplete final fit")
    vk, vx, y = validation()
    if (keys["date"].max() >= vk["date"].min() or
            not set(keys["id"]).isdisjoint(vk["id"])):
        raise ValueError("Training and validation overlap")
    vx = vx.to_pandas()
    y = np.asarray(y).reshape(-1)
    results, rejected = {}, []
    predictions = pd.DataFrame({"id": vk["id"].to_numpy(), "actual": y})
    for name, model in final.items():
        pred = forecast(exp, model, vx)
        if not eligible(pred, len(y)):
            rejected.append(name)
            continue
        predictions[name] = pred
        results[name] = score(y, pred)
        print(name, results[name])
    winner = select_best(results)
    path = ROOT / "models" / "pycaret" / report.name
    path.mkdir(parents=True, exist_ok=False)
    stem = str(path / "winner")
    exp.save_model(final[winner], stem, verbose=False)
    checksum = sha(path / "winner.pkl")
    write_json(path / "metadata.json", dict(winner=winner, sha256=checksum, **info))
    if sha(path / "winner.pkl") != checksum:
        raise ValueError("File changed")
    loaded = exp.load_model(stem, verbose=False)
    after = forecast(exp, loaded, vx)
    diff = float(np.max(np.abs(after - predictions[winner].to_numpy())))
    if not np.isfinite(diff) or diff > .01:
        raise ValueError("Reload failed")
    file = ROOT / "artifacts" / "pycaret" / report.name / "predictions.parquet"
    file.parent.mkdir(parents=True, exist_ok=False)
    predictions.to_parquet(file, index=False)
    info.update(validation=results, rejected=rejected, winner=winner,
                rows=len(y), max_reload_diff_rub=diff, prediction_digest=digest(after),
                model_sha256=checksum, predictions_sha256=sha(file))
    write_json(report / "metrics.json", info)
    print("Winner", winner, "reload diff", diff)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    pilot = parser.parse_args().pilot
    folder = ROOT / "docs" / "reports" / "pycaret" / (
        ("pilot_" if pilot else "run_") + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True)
    print(folder)
    with threadpool_limits(limits=1):
        run(pilot, folder)

