"""Optional integration test. Run in artifacts/venv-pycaret."""
import importlib.util
import pytest


@pytest.mark.skipif(importlib.util.find_spec("pycaret") is None,
                    reason="requires requirements-pycaret.lock")
def test_pycaret_mlp_f(tmp_path):
    from src.check_pycaret import probe
    result = probe(tmp_path)
    assert result["synthetic"] is True
    assert result["train_rows"] == 480
    assert result["holdout_rows"] == 120
    assert result["epochs"] == 24
    assert result["min_prediction"] > 0
    assert result["max_reload_diff_rub"] <= 0.01
