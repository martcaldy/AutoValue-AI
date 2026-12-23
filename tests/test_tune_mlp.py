import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from src.features import MODEL
from src.preprocessing import NUMERIC_FEATURES
from src.tune_mlp import choose, estimator, trajectory


def test_selection():
    rows = pd.DataFrame([
        (0.001, 1, 1, 1, 0), (0.001, 2, 2, 0, 1),
        (0.001, 3, 5, 0, 0), (0.0005, 3, 5, 0, 0),
        (0.0001, 4, 5, 0, 0), (0.0001, 2, 5.01, 0, 0),
    ], columns=["rate", "epoch", "sep_MAE", "train_NonPositiveCount", "sep_NonPositiveCount"])
    assert choose(rows)["rate"] == 0.0005
    with pytest.raises(ValueError):
        choose(rows.head(2))


@pytest.mark.parametrize("rate", [0.001, 0.0005, 0.0001])
def test_continuous_adam(rate):
    i = np.arange(256)
    x = pd.DataFrame({key: i % 8 + 1 if key in NUMERIC_FEATURES or key in
                      ("generation", "restyling", "listing_month") else ["a"] * 256
                      for key in MODEL})
    y = 500000. + i * 1200
    check = x.iloc[:10].copy()
    check["brand"] = "unknown"
    steps = list(trajectory(x, y, check, rate, 3))
    direct = estimator(rate, 3)
    assert direct.regressor["regressor"].learning_rate_init == rate
    with pytest.warns(ConvergenceWarning):
        direct.fit(x, y)
    np.testing.assert_allclose([s[0] for s in steps], direct.regressor_["regressor"].loss_curve_)
    np.testing.assert_allclose(steps[-1][1], direct.predict(x))
    np.testing.assert_allclose(steps[-1][2], direct.predict(check))

