import json

import numpy as np
import pandas as pd
import pytest

from src.mlp_store import align, load_mlp_f, RUN
from src.persistence import MODEL, versions
from src.compare_models import ranking, select_candidate


def sample():
    return pd.DataFrame(dict(id=[2,1], actual_price=[200.,100.], predicted_price=[210.,90.]))


def test_reorder():
    np.testing.assert_equal(align(sample(), [1,2], [100,200]), [90,210])


@pytest.mark.parametrize("col,value", [("id",1), ("id",None), ("id",4),
                                       ("actual_price",100.), ("predicted_price",np.nan)])
def test_mismatch(col,value):
    data = sample()
    data.loc[0,col] = value
    with pytest.raises(ValueError):
        align(data, [1,2], [100,200])


def test_rank_and_filter():
    table = ranking(np.array([1.,100.]), {"invalid":np.array([0.,100.]),
                                         "valid":np.array([1.,120.])})
    assert select_candidate(table) == "valid"
    assert table.set_index("model").loc["invalid","rank_MAE"] == 1
    with pytest.raises(ValueError):
        select_candidate(table[table.model=="invalid"])


@pytest.mark.parametrize("key", ["versions","features","model_sha256","run_id"])
def test_invalid_bundle(tmp_path, key, monkeypatch):
    from src.splits import sha
    path = tmp_path / "model.joblib"
    path.write_bytes(b"sample")
    meta = dict(versions=versions(), features=list(MODEL), model_sha256=sha(path),
                run_id=RUN, name="MLP-F")
    meta[key] = None
    (tmp_path / "metadata.json").write_text(json.dumps(meta), encoding="utf8")
    monkeypatch.setattr("joblib.load",lambda *args: pytest.fail("premature load"))
    with pytest.raises(ValueError, match=key):
        load_mlp_f(tmp_path)

