"""
Data Cleaning utilities for Task 3A (Option A: Data Cleaning Champion).

This module provides:
- Missing value summary, dropping mostly-empty columns, group-wise and simple imputation
- Outlier detection using IQR
- Outlier treatment (clip or median replacement)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IQRBounds:
    """IQR bounds for a numeric column."""
    lower: float
    upper: float
    q1: float
    q3: float
    iqr: float


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return missingness summary (count and percentage) for each column.
    """
    out = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2)
    }).sort_values("missing_pct", ascending=False)
    return out


def drop_sparse_columns(df: pd.DataFrame, max_missing_pct: float = 50.0) -> Tuple[pd.DataFrame, list]:
    """
    Drop columns whose share of missing values exceeds max_missing_pct.

    Filling a column that is mostly empty (e.g. Titanic `deck`, ~77% missing) with its mode
    invents data and creates a fake dominant category; dropping it is the honest choice.
    Returns the new frame and the list of dropped columns.
    """
    pct = df.isna().mean() * 100
    to_drop = pct[pct > max_missing_pct].index.tolist()
    return df.drop(columns=to_drop), to_drop


def fill_by_group_median(df: pd.DataFrame, column: str, group_cols: list) -> pd.DataFrame:
    """
    Impute a numeric column with the median of its group (e.g. age by sex and class),
    falling back to the overall median for groups that have no observed values.
    """
    out = df.copy()
    group_median = out.groupby(group_cols, observed=True)[column].transform("median")
    out[column] = out[column].fillna(group_median).fillna(out[column].median())
    return out


def fill_missing_values(
    df: pd.DataFrame,
    strategy_map: Optional[Dict[str, str]] = None,
    inplace: bool = False
) -> pd.DataFrame:
    """
    Fill missing values column-wise according to a provided strategy map.

    strategy_map example:
        {"age": "median", "income": "mean", "city": "mode"}

    Supported strategies: "mean", "median", "mode", "constant"
    For "constant", provide strategy_map like {"col":"constant"} and also set constants via df attrs if needed.
    """
    if not inplace:
        df = df.copy()

    if strategy_map is None:
        # Default: numeric->median, categorical->mode
        strategy_map = {}
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                strategy_map[col] = "median"
            else:
                strategy_map[col] = "mode"

    for col, strat in strategy_map.items():
        if col not in df.columns:
            continue

        if strat == "mean":
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].mean())
        elif strat == "median":
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
        elif strat == "mode":
            mode_val = df[col].mode(dropna=True)
            fill_val = mode_val.iloc[0] if len(mode_val) else np.nan
            df[col] = df[col].fillna(fill_val)
        elif strat == "constant":
            # Use a reasonable default constant based on dtype.
            fill_val = 0 if pd.api.types.is_numeric_dtype(df[col]) else "Unknown"
            df[col] = df[col].fillna(fill_val)
        else:
            raise ValueError(f"Unsupported strategy '{strat}' for column '{col}'.")

    return df


def iqr_bounds(series: pd.Series, k: float = 1.5) -> IQRBounds:
    """
    Compute IQR bounds for outlier detection.

    k=1.5 is standard Tukey rule.
    """
    s = series.dropna()
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return IQRBounds(lower=lower, upper=upper, q1=q1, q3=q3, iqr=iqr)


def detect_outliers_iqr(df: pd.DataFrame, column: str, k: float = 1.5) -> Tuple[pd.DataFrame, IQRBounds]:
    """
    Detect outliers in a column using IQR method.
    Returns a dataframe of outlier rows and the IQR bounds.
    """
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found.")
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise TypeError(f"Column '{column}' must be numeric for outlier detection.")

    bounds = iqr_bounds(df[column], k=k)
    mask = (df[column] < bounds.lower) | (df[column] > bounds.upper)
    return df.loc[mask].copy(), bounds


def treat_outliers(
    df: pd.DataFrame,
    column: str,
    method: str = "clip",
    k: float = 1.5,
    inplace: bool = False
) -> pd.DataFrame:
    """
    Treat outliers in a numeric column.

    method:
      - "clip": caps values to IQR bounds
      - "median": replaces outliers with the column median (computed on non-null values)

    Returns cleaned dataframe.
    """
    if not inplace:
        df = df.copy()

    _, bounds = detect_outliers_iqr(df, column=column, k=k)

    if method == "clip":
        df[column] = df[column].clip(lower=bounds.lower, upper=bounds.upper)
    elif method == "median":
        med = df[column].median()
        mask = (df[column] < bounds.lower) | (df[column] > bounds.upper)
        df.loc[mask, column] = med
    else:
        raise ValueError("method must be one of: 'clip', 'median'.")

    return df
