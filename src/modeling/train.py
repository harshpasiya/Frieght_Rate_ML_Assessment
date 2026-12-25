import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
from sklearn.pipeline import Pipeline

from src.config import TARGET_COL
from src.modeling.candidates import make_ridge_model
from src.modeling.preprocessing import model_frame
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
    return make_ridge_model(alpha=1000.0)


def evaluate(train_df: pd.DataFrame, holdout_month: str = "2025-10") -> dict:
    fit_df, holdout_df, cutoff = chronological_holdout(train_df, holdout_month)
    fit_frame = model_frame(fit_df)
    holdout_frame = model_frame(holdout_df)
    y_fit = pd.to_numeric(fit_df[TARGET_COL], errors="coerce")
    y_holdout = pd.to_numeric(holdout_df[TARGET_COL], errors="coerce")

    model = make_model()
    model.fit(fit_frame, y_fit)
    predictions = model.predict(holdout_frame)
    baseline = np.full(len(holdout_df), y_fit.mean())

    report = {
        "holdout_period": cutoff,
        "fit_rows": len(fit_df),
        "holdout_rows": len(holdout_df),
        "mean_baseline": metrics(y_holdout, baseline),
        "ridge_alpha_1000": metrics(y_holdout, predictions),
    }
    return report


def fit_final(train_df: pd.DataFrame) -> Pipeline:
    frame = model_frame(train_df)
    target = pd.to_numeric(train_df[TARGET_COL], errors="coerce")
    model = make_model()
    model.fit(frame, target)
    return model


def write_evaluation_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
