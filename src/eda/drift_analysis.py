import pandas as pd

from src.config import CAT_COLS, DATE_COL, GEO_COLS, NUM_COLS, TARGET_COL


def _date_range(df: pd.DataFrame) -> dict:
    dates = pd.to_datetime(df[DATE_COL], errors="coerce") if DATE_COL in df else pd.Series(dtype="datetime64[ns]")
    valid = dates.dropna()
    if valid.empty:
        return {"min": None, "max": None}
    return {"min": valid.min().isoformat(), "max": valid.max().isoformat()}


def _numeric_summary(series: pd.Series) -> dict:
    values = pd.to_numeric(series, errors="coerce")
    return {
        "missing": int(values.isna().sum()),
        "mean": None if values.dropna().empty else float(values.mean()),
        "std": None if values.dropna().empty else float(values.std()),
        "median": None if values.dropna().empty else float(values.median()),
    }


def compare_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    dec_df: pd.DataFrame,
) -> dict:
    """Compare train, validation, and December dataset characteristics."""
    report = {
        "date_coverage": {
            "train": _date_range(train_df),
            "val": _date_range(val_df),
            "dec": _date_range(dec_df),
        }
    }

    numeric_columns = [
        column
        for column in NUM_COLS + GEO_COLS + [TARGET_COL]
        if column in train_df and column in val_df
    ]
    report["numeric_distributions"] = {
        column: {
            "train": _numeric_summary(train_df[column]),
            "val": _numeric_summary(val_df[column]),
        }
        for column in numeric_columns
    }

    categorical_columns = [
        column
        for column in CAT_COLS
        if column in train_df and column in val_df
    ]
    categorical_report = {}
    for column in categorical_columns:
        train_freq = (
            train_df[column]
            .astype("string")
            .str.strip()
            .fillna("__MISSING__")
            .value_counts(normalize=True)
        )
        val_freq = (
            val_df[column]
            .astype("string")
            .str.strip()
            .fillna("__MISSING__")
            .value_counts(normalize=True)
        )
        categorical_report[column] = {
            "train_only": sorted(set(train_freq.index) - set(val_freq.index), key=str),
            "val_only": sorted(set(val_freq.index) - set(train_freq.index), key=str),
            "train_top": train_freq.head(10).to_dict(),
            "val_top": val_freq.head(10).to_dict(),
        }
    report["categorical_frequencies"] = categorical_report

    if {"pickup", "delivery"}.issubset(train_df.columns) and {"pickup", "delivery"}.issubset(val_df.columns):
        train_lanes = (
            train_df["pickup"].astype("string").str.strip()
            + " -> "
            + train_df["delivery"].astype("string").str.strip()
        )
        val_lanes = (
            val_df["pickup"].astype("string").str.strip()
            + " -> "
            + val_df["delivery"].astype("string").str.strip()
        )
        train_set = set(train_lanes.dropna())
        val_set = set(val_lanes.dropna())
        report["lane_coverage"] = {
            "train_unique": len(train_set),
            "val_unique": len(val_set),
            "train_only": sorted(train_set - val_set),
            "val_only": sorted(val_set - train_set),
            "shared": len(train_set & val_set),
        }

    if "lane" in dec_df:
        dec_lanes = dec_df["lane"].astype("string").str.strip()
    elif {"pickup", "delivery"}.issubset(dec_df.columns):
        dec_lanes = (
            dec_df["pickup"].astype("string").str.strip()
            + " -> "
            + dec_df["delivery"].astype("string").str.strip()
        )
    else:
        dec_lanes = pd.Series(dtype="string")
    report["december_lanes"] = dec_lanes.value_counts(dropna=False).to_dict()
    report["december_fixed_lane"] = (
        dec_lanes.nunique(dropna=True) == 1
        and dec_lanes.dropna().eq("Lexington -> Fort Wayne").all()
    )

    return report
