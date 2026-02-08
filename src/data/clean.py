from __future__ import annotations

import re
import numpy as np
import pandas as pd


def parse_year_to_int(x) -> float:
    """
    Converts different year formats to an integer year.

    Examples:
    - "2014/15" -> 2014
    - "2010/11" -> 2010
    - 2013 -> 2013
    """
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    m = re.match(r"^(\d{4})", s)
    if m:
        return int(m.group(1))
    return np.nan


def coerce_numeric(series: pd.Series) -> pd.Series:
    """
    Converts a pandas Series to numeric.
    Handles dataset quirks: '.' used as missing, commas in numbers.
    """
    s = series.astype(str).str.strip()
    s = s.replace({".": np.nan, "": np.nan, "nan": np.nan})
    s = s.str.replace(",", "", regex=False)
    return pd.to_numeric(s, errors="coerce")
