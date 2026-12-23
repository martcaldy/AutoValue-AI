import numpy as np
import pytest
from src.pycaret_compare import CalendarCV, select_best, eligible


def test_calendar():
    months = np.repeat(np.arange(1, 9), 3)
    cv = CalendarCV(months)
    splits = list(cv.split(months))
    assert len(splits) == cv.get_n_splits() == 2
    for (train, test), end in zip(splits, [4, 6]):
        assert months[train].max() == end
        assert set(months[test]) == {end + 1, end + 2}
    with pytest.raises(ValueError):
        list(cv.split(months[:-1]))


@pytest.mark.parametrize("bad", [[1, 8, 4], list(range(1, 10)), [1, 2, 3]])
def test_bad_calendar(bad):
    with pytest.raises(ValueError):
        CalendarCV(bad)


@pytest.mark.parametrize("bad", [0, -1, np.inf, np.nan])
def test_reject_bad_prediction(bad):
    assert not eligible([1, bad], 2)
    assert not eligible([1], 2)
    assert eligible([1, 2], 2)


def test_select():
    rows = {"a": {"MAE": 10}, "b": {"MAE": 4}, "c": {"MAE": float("nan")}}
    assert select_best(rows) == "b"
    with pytest.raises(ValueError):
        select_best({"x": {"MAE": float("inf")}})



def test_report_rejects_path():
    pytest.importorskip("pycaret")
    from src.pycaret_report import verify
    with pytest.raises(ValueError, match="Invalid run ID"):
        verify("../bad")


def test_render_report(tmp_path):
    import pandas as pd
    from src.pycaret_report import render
    pd.DataFrame({"Candidate": ["RidgeLog"], "MAE": [20]}).to_csv(
        tmp_path / "cv.csv", index=False)
    stats = dict(MAE=21, RMSE=30, R2=.7, MedAPE=12, HitRate_15=68,
                 Bias=-10, UnderpredictionRate=55)
    render(tmp_path, dict(run="sample", validation={"RidgeLog": stats},
                          september={"RidgeLog": stats}, winner="RidgeLog",
                          max_reload_diff_rub=0))
    assert "data:image/png;base64," in (tmp_path / "report.html").read_text("utf8")
    assert (tmp_path / "comparison.png").read_bytes().startswith(b"\x89PNG")

