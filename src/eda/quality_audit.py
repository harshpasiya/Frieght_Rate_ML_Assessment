import numpy as np
import pandas as pd

from src.config import CAT_COLS, DATE_COL, GEO_COLS, ID_COL, NUM_COLS, TARGET_COL


def _numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def quality_audit(df: pd.DataFrame) -> dict:
    """Return schema and data-quality findings for one DataFrame."""
    report = {
        "shape": {"rows": int(len(df)), "columns": int(len(df.columns))},
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missing_values": df.isna().sum().astype(int).to_dict(),
        "missing_percent": (df.isna().mean() * 100).round(2).astype(float).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": (
            int(df[ID_COL].duplicated().sum()) if ID_COL in df.columns else 0
        ),
    }

    if DATE_COL in df.columns:
        parsed_date = pd.to_datetime(df[DATE_COL], errors="coerce")
        report["invalid_dates"] = int(parsed_date.isna().sum())
        report["date_range"] = (
            None
            if parsed_date.notna().sum() == 0
            else {
                "min": parsed_date.min().isoformat(),
                "max": parsed_date.max().isoformat(),
            }
        )

    numeric_columns = [
        column
        for column in NUM_COLS + [TARGET_COL]
        if column in df.columns
    ]
    invalid_numeric = {}
    nonfinite_numeric = {}
    for column in numeric_columns:
        values = _numeric_series(df, column)
        invalid_numeric[column] = int(values.isna().sum())
        nonfinite_numeric[column] = int(
            np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).sum()
        )
    report["invalid_numeric"] = invalid_numeric
    report["nonfinite_numeric"] = nonfinite_numeric

    positive_columns = [
        column
        for column in ["distance", "weight", TARGET_COL]
        if column in df.columns
    ]
    report["non_positive_values"] = {}
    for column in positive_columns:
        values = _numeric_series(df, column)
        report["non_positive_values"][column] = int(
            (values.notna() & (values <= 0)).sum()
        )

    geo_issues = {}
    if set(GEO_COLS).issubset(df.columns):
        lat_cols = [GEO_COLS[0], GEO_COLS[2]]
        lon_cols = [GEO_COLS[1], GEO_COLS[3]]
        for column in lat_cols:
            values = _numeric_series(df, column)
            geo_issues[column] = int(
                (values.notna() & ~values.between(-90, 90)).sum()
            )
        for column in lon_cols:
            values = _numeric_series(df, column)
            geo_issues[column] = int(
                (values.notna() & ~values.between(-180, 180)).sum()
            )
    report["invalid_geo_coordinates"] = geo_issues

    report["categorical_cardinality"] = {
        column: int(df[column].nunique(dropna=False))
        for column in CAT_COLS
        if column in df.columns
    }

    helper_columns = ["haversine_miles", "circuity_ratio", "rate_per_mile"]
    report["helper_missing_values"] = {
        column: int(df[column].isna().sum())
        for column in helper_columns
        if column in df.columns
    }

    return report


def audit_datasets(datasets: dict[str, pd.DataFrame]) -> dict[str, dict]:
    """Run quality_audit for every named dataset."""
    return {name: quality_audit(df) for name, df in datasets.items()}
