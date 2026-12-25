import pandas as pd


def clean_weights(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if "weight" not in result:
        return result
    weight = pd.to_numeric(result["weight"], errors="coerce")
    result["weight"] = weight.mask(weight.notna() & (weight < 0), weight.abs())
    return result


def target_ppm_outlier_mask(df: pd.DataFrame) -> pd.Series:
    if not {"posted_rate", "distance", "equipment"}.issubset(df.columns):
        return pd.Series(False, index=df.index)

    ppm = pd.to_numeric(df["posted_rate"], errors="coerce") / pd.to_numeric(
        df["distance"], errors="coerce"
    )
    equipment_median = ppm.groupby(df["equipment"]).transform("median")
    return (ppm < equipment_median * 0.4) | (ppm > equipment_median * 2.5)


def clean_training(df: pd.DataFrame) -> pd.DataFrame:
    result = clean_weights(df)
    outliers = target_ppm_outlier_mask(result)
    return result.loc[~outliers].copy()


def prepare_model_input(df: pd.DataFrame) -> pd.DataFrame:
    return clean_weights(df)
