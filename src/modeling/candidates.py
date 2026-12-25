import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.modeling.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    model_frame,
)
from src.modeling.split import chronological_holdout


def make_ridge_model(alpha: float = 10.0) -> Pipeline:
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
                OneHotEncoder(handle_unknown="ignore"),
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
                        ("scale", StandardScaler(with_mean=False)),
                    ]
                ),
                numeric_columns,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def evaluate_ridge(
    train_df: pd.DataFrame,
    holdout_month: str = "2025-10",
    alpha: float = 10.0,
) -> dict:
    fit_df, holdout_df, cutoff = chronological_holdout(train_df, holdout_month)
    model = make_ridge_model(alpha)
    model.fit(model_frame(fit_df), fit_df["posted_rate"])
    predictions = model.predict(model_frame(holdout_df))
    return {
        "cutoff": cutoff,
        "model": model,
        "fit_df": fit_df,
        "holdout_df": holdout_df,
        "predictions": predictions,
    }
