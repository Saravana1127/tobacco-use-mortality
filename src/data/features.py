from __future__ import annotations

import pandas as pd


def make_label_median_by_sex(
    df: pd.DataFrame,
    target_col: str,
    sex_col: str = "Sex",
) -> pd.Series:
    """
    Binary label:
    1 if target value is above the median for that Sex group, else 0.
    """
    med = df.groupby(sex_col)[target_col].transform("median")
    return (df[target_col] > med).astype(int)
