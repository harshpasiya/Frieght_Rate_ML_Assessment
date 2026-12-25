import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
from sklearn.pipeline import Pipeline

from src.config import TARGET_COL
from src.modeling.cleaning import clean_training, prepare_model_input, target_ppm_outlier_mask
from src.modeling.preprocessing import make_preprocessor, model_frame
from src.modeling.split import chronological_holdout


def metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    y_true_values = y_true.to_numpy(dtype=float)
    y_pred_values = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true_values, y_pred_values)),
        "rmse": float(np.sqrt(mean_squared_error(y_true_values, y_pred_values))),
        "r2": float(r2_score(y_true_values, y_pred_values)),
    }


def make_model() -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", make_preprocessor()),
            (
                "model",
                HistGradientBoostingRegressor(
                    learning_rate=0.08,
                    max_iter=300,
                    max_leaf_nodes=31,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate(train_df: pd.DataFrame, holdout_month: str = "2025-10") -> dict:
    fit_df, holdout_df, cutoff = chronological_holdout(train_df, holdout_month)
    fit_df = clean_training(fit_df)
    holdout_df = prepare_model_input(holdout_df)
    fit_frame = model_frame(fit_df)
    holdout_frame = model_frame(holdout_df)
    y_fit = pd.to_numeric(fit_df[TARGET_COL], errors="coerce")
    y_holdout = pd.to_numeric(holdout_df[TARGET_COL], errors="coerce")
    odd = target_ppm_outlier_mask(holdout_df)
    clean_holdout = ~odd

    model = make_model()
    model.fit(fit_frame, y_fit)
    predictions = model.predict(holdout_frame)
    baseline = np.full(len(holdout_df), y_fit.mean())
    median_ppm = (
        fit_df.assign(_ppm=pd.to_numeric(fit_df[TARGET_COL]) / pd.to_numeric(fit_df["distance"]))
        .groupby("equipment")["_ppm"]
        .median()
    )
    fair_baseline = pd.to_numeric(holdout_df["distance"]) * holdout_df["equipment"].map(median_ppm)

    report = {
        "holdout_period": cutoff,
        "fit_rows": len(fit_df),
        "holdout_rows": len(holdout_df),
        "odd_holdout_rows": int(odd.sum()),
        "mean_baseline": metrics(y_holdout, baseline),
        "median_ppm_baseline": metrics(y_holdout, fair_baseline),
        "gradient_boosting_full": metrics(y_holdout, predictions),
        "gradient_boosting_excluding_odd": metrics(
            y_holdout[clean_holdout], predictions[clean_holdout.to_numpy()]
        ),
        "odd_holdout": metrics(y_holdout[odd], predictions[odd.to_numpy()]),
    }
    return report


def fit_final(train_df: pd.DataFrame) -> Pipeline:
    train_df = clean_training(train_df)
    frame = model_frame(train_df)
    target = pd.to_numeric(train_df[TARGET_COL], errors="coerce")
    model = make_model()
    model.fit(frame, target)
    return model


def write_evaluation_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
