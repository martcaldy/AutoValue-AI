def test_environment():
    import io
    import sys
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    import pandas as pd
    import polars as pl
    import pyarrow
    import pytest
    import scipy
    import seaborn
    import sklearn

    assert sys.version_info[:3] == (3, 11, 9)
    assert sys.prefix != sys.base_prefix
    frame = pd.DataFrame({"price": np.array([500000, 900000])})
    stream = io.BytesIO()
    frame.to_parquet(stream, engine="pyarrow", index=False)
    stream.seek(0)
    assert pl.read_parquet(stream)["price"].to_list() == [500000, 900000]
