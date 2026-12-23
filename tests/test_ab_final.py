import pytest
import numpy as np
from scipy.stats import chi2_contingency, fisher_exact
from src.ab_final import compare, metrics, verify_prices, segments, save_once


def test_direction():
    r = compare(30, 80, 100)
    assert r["decision"]=="PROMOTE_B" and r["low"]>0
    assert r["p"]==pytest.approx(chi2_contingency([[30,70],[80,20]],correction=False)[1],rel=1e-12,abs=0)
    reverse = compare(80,30,100)
    assert reverse["high"]==pytest.approx(-r["low"])
    assert reverse["decision"]=="KEEP_A"
    assert compare(30,31,100)["decision"]=="KEEP_A"
    assert compare(50,50,100)["p"]==1
    assert compare(700,745,1600)["decision"]=="KEEP_A"
    assert compare(700,765,1600)["decision"]=="PROMOTE_B"


def test_rare():
    r=compare(0,3,100)
    assert r["method"]=="fisher" and r["relative"] is None
    assert r["p"]==pytest.approx(fisher_exact([[0,100],[3,97]])[1])
    assert compare(0,0,100)["decision"]=="KEEP_A"
    assert compare(100,100,100)["p"]==1
    assert compare(4,6,100)["method"]=="z"
    with pytest.raises(ValueError):
        compare(2,3,2)


def test_metrics():
    m=metrics([100,200],[115,160])
    assert m["hits"]==1 and m["mae"]==27.5 and m["medape"]==pytest.approx(17.5)
    assert m["rmse"]==pytest.approx(np.sqrt(912.5))
    for bad in ([],[0],[np.nan],[np.inf],[120,130]):
        with pytest.raises(ValueError):
            metrics([100],bad)


def test_tolerance():
    assert verify_prices([100],[110],[110.001])<0.01
    for x in (115.001,114, np.nan):
        with pytest.raises(ValueError):
            verify_prices([100],[115],[x])


def test_segments():
    s=segments(["x","x","y"],["A","B","B"],[10,20,30])
    assert s[0]["A"]==dict(n=1,mae=10)
    assert s[1]["A"]==dict(n=0,mae=None)


def test_immutable(tmp_path):
    path=tmp_path/"result.json"
    save_once(path,{"a":1})
    with pytest.raises(FileExistsError):
        save_once(path,{"a":2})

