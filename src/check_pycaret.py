"""Smoke test on synthetic rows only. Run from the project root."""
import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from threadpoolctl import threadpool_limits

from src.features import MODEL
from src.mlp_f import build_mlp_f


def sample():
    i = np.arange(600)
    age = 1 + i % 15
    km = age * (10000 + i % 17 * 400)
    power = 90 + 10 * (i % 9)
    dates = pd.date_range("2022-01-01", periods=len(i))
    frame = pd.DataFrame(dict(
        brand=np.where(i % 2, "A", "B"), model=np.where(i % 2, "X", "Y"),
        region="R", vehicle_age=age, km=km, engine="petrol", power=power,
        liters=2.0, transmission="auto", drive="front", body="sedan",
        steering="left", generation=i % 3, restyling=i % 2,
        annual_mileage=km / age, power_per_liter=power / 2,
        listing_year=dates.year, listing_month=dates.month,
    ), columns=list(MODEL))
    frame["price"] = 1400000 + power * 1500 - age * 40000 - km
    return frame


def probe(directory):
    from pycaret.regression import RegressionExperiment
    data = sample()
    train, holdout = data.iloc[:480], data.iloc[480:]
    experiment = RegressionExperiment()
    with threadpool_limits(limits=1):
        experiment.setup(data=train.copy(), test_data=holdout.copy(), target="price",
                         preprocess=False, data_split_shuffle=False, fold_shuffle=False,
                         fold_strategy=TimeSeriesSplit(n_splits=2), session_id=42,
                         n_jobs=1, html=False, verbose=False, system_log=False,
                         memory=False)
        if not experiment.get_config("X_train").index.equals(train.index):
            raise ValueError("Training order changed")
        model = experiment.create_model(build_mlp_f(), cross_validation=False,
                                        verbose=False)
        epochs = int(model.regressor_["regressor"].n_iter_)
        path = str(Path(directory) / "synthetic_mlp")
        x = holdout.drop(columns="price")
        def predict(estimator):
            result = experiment.predict_model(estimator, data=x.copy(), verbose=False,
                                              round=10)
            values = result["prediction_label"].to_numpy(dtype=float)
            if len(values) != len(x) or not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError("Invalid predictions")
            return values
        before = predict(model)
        experiment.save_model(model, path, verbose=False)
        after = predict(experiment.load_model(path, verbose=False))
    delta = float(np.max(np.abs(before - after)))
    if delta > 0.01 or epochs != 24:
        raise ValueError((delta, epochs))
    return dict(synthetic=True, python=platform.python_version(),
                versions={k: version(k) for k in ("pycaret", "joblib", "scikit-learn",
                          "pandas", "numpy", "scipy")}, train_rows=len(train),
                holdout_rows=len(x), epochs=epochs, min_prediction=float(before.min()),
                max_reload_diff_rub=delta)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        result = probe(tmp)
    output = Path("docs/reports/pycaret/probe.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, indent=2)
    output.write_text(report + "\n", encoding="utf-8")
    print(report)
