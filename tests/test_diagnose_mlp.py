import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from src.diagnose_mlp import candidate, observe, select, windows


def test_windows():
    for m, train, check in windows(np.arange(1, 10)):
        assert train.sum() == m-1 and check.sum() == 1
        assert not (train & check).any()


def test_selection():
    df = pd.DataFrame([dict(code=c, epoch=e, mae=v, bad=(c=="A"), hit=50, bias=0,
                            month=m, seed=s)
                       for c,e,v in [("A",1,1),("B",2,4),("B",3,4),("C",2,6)]
                       for m in (7,8,9) for s in (17,42,73)])
    out = select(df)
    assert list(out.code) == ["B","C"] and out.iloc[0].epoch == 2
    with pytest.raises(ValueError):
        select(df.iloc[1:])


@pytest.mark.parametrize("code", ["A", "B", "G", "H"])
def test_observe(code):
    net = candidate(code, 42, 3).regressor["regressor"]
    x = np.arange(800).reshape(200,4)/800
    y = x[:,0]
    states = []
    observe(net, x, y, lambda n: states.append(n.predict(x)))
    assert len(states) == 3
    for i, pred in enumerate(states, 1):
        ref = candidate(code, 42, i).regressor["regressor"]
        with pytest.warns(ConvergenceWarning):
            ref.fit(x,y)
        np.testing.assert_allclose(pred, ref.predict(x))


def test_independent_columns():
    def cols(code):
        return candidate(code, 42, 3).regressor["preprocessing"]["columns"].transformers[0][2]
    assert "listing_year" not in cols("E")
    assert "listing_year" in cols("A")

