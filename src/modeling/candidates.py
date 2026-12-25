import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.modeling.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    engineer_features,
)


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


def make_auxiliary_hist_gradient_model() -> Pipeline:
    numeric_columns = NUMERIC_FEATURES + [
        "market_index",
        "quote_signal",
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
                SimpleImputer(strategy="median", keep_empty_features=True),
                numeric_columns,
            ),
        ]
    )
    model = HistGradientBoostingRegressor(
        learning_rate=0.08,
        max_iter=300,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=42,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def auxiliary_frame(df: pd.DataFrame) -> pd.DataFrame:
    required = CATEGORICAL_FEATURES + NUMERIC_FEATURES + [
        "market_index",
        "quote_signal",
        "date",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing auxiliary-feature columns: {missing}")
    return engineer_features(df)
