"""Stateless factory. Fit each instance only on its training fold."""
import numpy as np
import pandas as pd
import polars as pl
from scipy.sparse import csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import MODEL

NUMERIC_FEATURES = [
    "vehicle_age", "km", "power", "liters", "annual_mileage",
    "power_per_liter", "listing_year",
]
CATEGORICAL_FEATURES = [
    "brand", "model", "region", "engine", "transmission", "drive",
    "body", "steering", "generation", "restyling", "listing_month",
]


def _prepare(frame):
    if not isinstance(frame, (pd.DataFrame, pl.DataFrame)):
        raise TypeError("Ожидается таблица pandas или Polars")
    columns = list(frame.columns)
    missing = set(MODEL) - set(columns)
    extra = set(columns) - set(MODEL)
    if missing or extra or len(columns) != len(set(columns)):
        raise ValueError(f"Проверьте поля и повторы. Отсутствуют {missing}, лишние {extra}")
    if isinstance(frame, pl.DataFrame):
        frame = frame.to_pandas()
    data = {}
    for key in NUMERIC_FEATURES:
        data[key] = pd.to_numeric(frame[key], errors="raise").astype("float64")
    for key in CATEGORICAL_FEATURES:
        col = frame[key]
        if key in ("generation", "restyling", "listing_month"):
            # Same code for 1, 1.0 and "1". Preserve nulls until imputation.
            col = pd.to_numeric(col, errors="raise").astype("Int64")
        data[key] = col.astype("string").to_numpy(dtype=object, na_value=np.nan)
    return pd.DataFrame(data, index=frame.index, columns=list(MODEL))


def _names(transformer, input_features):
    return np.asarray(MODEL, dtype=object)


def build_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True,
                                  keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=5, sparse_output=True)),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], sparse_threshold=1.0)
    return Pipeline([
        ("schema", FunctionTransformer(_prepare, feature_names_out=_names)),
        ("columns", columns),
        # ColumnTransformer can emit dense output on constant toy inputs.
        ("csr", FunctionTransformer(csr_matrix, feature_names_out="one-to-one")),
    ])

