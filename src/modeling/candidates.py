import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.modeling.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def make_ridge_model(alpha: float = 1000.0) -> Pipeline:
    numeric_columns = NUMERIC_FEATURES + [
        "day_of_year",
        "month",
        "month_sin",
        "month_cos",
        "day_sin",
        "day_cos",
    ]
    preprocessor = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", Ridge(alpha=alpha))])
