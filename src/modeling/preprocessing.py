import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


COMMON_FEATURES = ["pickup", "delivery", "distance", "equipment", "weight"]
CATEGORICAL_FEATURES = ["pickup", "delivery", "equipment"]
NUMERIC_FEATURES = ["distance", "weight"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    dates = pd.to_datetime(result["date"], errors="coerce")
    result["day_of_year"] = dates.dt.dayofyear
    result["month"] = dates.dt.month
    result["month_sin"] = np.sin(2 * np.pi * result["month"] / 12)
    result["month_cos"] = np.cos(2 * np.pi * result["month"] / 12)
    result["day_sin"] = np.sin(2 * np.pi * result["day_of_year"] / 366)
    result["day_cos"] = np.cos(2 * np.pi * result["day_of_year"] / 366)
    return result


def make_preprocessor() -> ColumnTransformer:
    categorical = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ]
    )
    numeric_columns = NUMERIC_FEATURES + [
        "day_of_year",
        "month",
        "month_sin",
        "month_cos",
        "day_sin",
        "day_cos",
    ]
    numeric = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    )
    return ColumnTransformer(
        transformers=[
            ("categorical", categorical, CATEGORICAL_FEATURES),
            ("numeric", numeric, numeric_columns),
        ]
    )


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in COMMON_FEATURES + ["date"] if column not in df.columns]
    if missing:
        raise ValueError(f"Missing modeling columns: {missing}")
    return engineer_features(df)
