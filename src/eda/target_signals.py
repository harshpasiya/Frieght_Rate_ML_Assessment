import pandas as pd

from src.config import CAT_COLS, DATE_COL, NUM_COLS, TARGET_COL


def _series_stats(series: pd.Series) -> dict:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {
            "count": 0,
            "missing": int(series.isna().sum()),
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "q25": None,
            "q75": None,
            "max": None,
        }
    quantiles = values.quantile([0.25, 0.75])
    return {
        "count": int(values.count()),
        "missing": int(series.isna().sum()),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std()),
        "min": float(values.min()),
        "q25": float(quantiles.loc[0.25]),
        "q75": float(quantiles.loc[0.75]),
        "max": float(values.max()),
    }


def _categorical_target_stats(df: pd.DataFrame, column: str) -> dict:
    work = df[[column, TARGET_COL]].copy()
    work[column] = work[column].astype("string").str.strip().fillna("__MISSING__")
    work[TARGET_COL] = pd.to_numeric(work[TARGET_COL], errors="coerce")
    rows = []
    for category, group in work.groupby(column, dropna=False):
        target = group[TARGET_COL].dropna()
        if target.empty:
            continue
        rows.append(
            {
                "category": str(category),
                "count": int(len(target)),
                "mean_target": float(target.mean()),
                "median_target": float(target.median()),
            }
        )
    return {
        "count": len(work[column]),
        "categories": sorted(rows, key=lambda row: (-row["count"], row["category"]))[
            :20
        ],
    }


def analyze_target_signals(train_df: pd.DataFrame) -> dict:
    """Summarize target distribution, relationships, temporal patterns, and leakage candidates."""
    if TARGET_COL not in train_df.columns:
        raise ValueError(f"{TARGET_COL} is required for target signal analysis")

    target = pd.to_numeric(train_df[TARGET_COL], errors="coerce")
    report = {
        "target_distribution": _series_stats(train_df[TARGET_COL]),
        "target_non_positive": int((target.notna() & (target <= 0)).sum()),
        "categorical_signals": {
            column: _categorical_target_stats(train_df, column)
            for column in CAT_COLS
            if column in train_df.columns
        },
    }

    candidate_numeric = [
        column
        for column in NUM_COLS + ["haversine_miles", "circuity_ratio", "rate_per_mile"]
        if column in train_df.columns and column != TARGET_COL
    ]
    correlations = {}
    for column in candidate_numeric:
        values = pd.to_numeric(train_df[column], errors="coerce")
        valid = target.notna() & values.notna()
        if valid.sum() >= 3 and target[valid].nunique() > 1 and values[valid].nunique() > 1:
            correlations[column] = float(target[valid].corr(values[valid]))
        else:
            correlations[column] = None
    report["target_correlations"] = correlations

    if DATE_COL in train_df.columns:
        dates = pd.to_datetime(train_df[DATE_COL], errors="coerce")
        temporal = pd.DataFrame({"date": dates, "target": target}).dropna()
        temporal["period"] = temporal["date"].dt.to_period("M").astype(str)
        report["monthly_target"] = {
            period: _series_stats(group["target"])
            for period, group in temporal.groupby("period", sort=True)
        }

        report["date_coverage"] = {
            "min": None if temporal.empty else temporal["date"].min().isoformat(),
            "max": None if temporal.empty else temporal["date"].max().isoformat(),
        }

    if {"pickup", "delivery"}.issubset(train_df.columns):
        work = train_df.copy()
        work["lane"] = (
            work["pickup"].astype("string").str.strip()
            + " -> "
            + work["delivery"].astype("string").str.strip()
        )
        report["lane_target_signals"] = _categorical_target_stats(work, "lane")

    suspicious = {}
    for column in ["haversine_miles", "distance"]:
        if column in train_df.columns:
            values = pd.to_numeric(train_df[column], errors="coerce")
            suspicious[column] = int((values.notna() & (values <= 0)).sum())
    report["suspicious_derived_or_route_values"] = suspicious

    return report
