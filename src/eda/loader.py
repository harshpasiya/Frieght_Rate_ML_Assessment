from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATE_COL,
    DEC_PATH,
    GEO_COLS,
    TARGET_COL,
    TRAIN_PATH,
    VAL_PATH,
)


EARTH_RADIUS_MILES = 3958.8


def haversine_miles(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Return great-circle distance in miles for two coordinate pairs."""
    lat1, lon1, lat2, lon2 = np.radians([lat1, lon1, lat2, lon2])
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    haversine = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2.0) ** 2
    )
    haversine = np.clip(haversine, 0.0, 1.0)
    central_angle = 2 * np.arcsin(np.sqrt(haversine))
    return EARTH_RADIUS_MILES * central_angle


def _load_single_csv(path: Path) -> pd.DataFrame:
    """Load one CSV and preserve its original date value for auditing."""
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")

    df = pd.read_csv(path)
    if DATE_COL in df.columns:
        df[f"{DATE_COL}_raw"] = df[DATE_COL]
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    return df


def add_eda_helper_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with derived columns useful for EDA."""
    result = df.copy()

    if {"pickup", "delivery"}.issubset(result.columns):
        result["lane"] = (
            result["pickup"].astype("string").str.strip()
            + " -> "
            + result["delivery"].astype("string").str.strip()
        )

    if set(GEO_COLS).issubset(result.columns):
        geo = result[GEO_COLS].apply(pd.to_numeric, errors="coerce")
        result["haversine_miles"] = [
            haversine_miles(*row)
            if all(pd.notna(value) for value in row)
            else np.nan
            for row in geo.itertuples(index=False, name=None)
        ]

        if "distance" in result.columns:
            route_distance = pd.to_numeric(result["distance"], errors="coerce")
            haversine = pd.to_numeric(result["haversine_miles"], errors="coerce")
            result["circuity_ratio"] = route_distance.div(haversine).where(
                haversine.gt(0)
            )

    if TARGET_COL in result.columns and "distance" in result.columns:
        route_distance = pd.to_numeric(result["distance"], errors="coerce")
        target = pd.to_numeric(result[TARGET_COL], errors="coerce")
        result["rate_per_mile"] = target.div(route_distance).where(
            route_distance.gt(0)
        )

    return result


def load_datasets(
    add_helper_cols: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the train, validation, and December datasets."""
    train_df = _load_single_csv(TRAIN_PATH)
    val_df = _load_single_csv(VAL_PATH)
    dec_df = _load_single_csv(DEC_PATH)

    if add_helper_cols:
        train_df = add_eda_helper_cols(train_df)
        val_df = add_eda_helper_cols(val_df)
        dec_df = add_eda_helper_cols(dec_df)

    return train_df, val_df, dec_df
