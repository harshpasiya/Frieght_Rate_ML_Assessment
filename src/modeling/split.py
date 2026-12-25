import pandas as pd


def chronological_holdout(
    df: pd.DataFrame,
    holdout_month: str,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    work = df.copy()
    work["_parsed_date"] = pd.to_datetime(work["date"], errors="coerce")
    if work["_parsed_date"].isna().any():
        raise ValueError("The split data contains invalid dates")

    holdout_period = pd.Period(holdout_month, freq="M")
    periods = work["_parsed_date"].dt.to_period("M")
    fit = work.loc[periods < holdout_period].drop(columns="_parsed_date")
    holdout = work.loc[periods == holdout_period].drop(columns="_parsed_date")

    if fit.empty or holdout.empty:
        raise ValueError(
            f"Holdout month {holdout_month} must have fit and holdout rows"
        )
    cutoff = str(holdout_period)
    return fit, holdout, cutoff
