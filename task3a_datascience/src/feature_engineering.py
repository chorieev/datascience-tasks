"""
Feature Engineering utilities for Task 3A (Option A: Data Cleaning Champion).

Creates derived features:
- age_group: binned age
- family_size: siblings/spouses + parents/children + the passenger
- log_column: log(1 + x) transform for right-skewed values such as fare
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def add_age_group(
    df: pd.DataFrame,
    age_col: str = "age",
    new_col: str = "age_group"
) -> pd.DataFrame:
    """
    Create an age group categorical feature.
    """
    out = df.copy()
    out[new_col] = pd.cut(
        out[age_col],
        bins=[-np.inf, 12, 25, 40, 60, np.inf],
        labels=["Child", "Young", "Adult", "Middle-Age", "Senior"]
    )
    return out


def add_family_size(
    df: pd.DataFrame,
    sibsp_col: str = "sibsp",
    parch_col: str = "parch",
    new_col: str = "family_size"
) -> pd.DataFrame:
    """
    Example derived feature commonly used on Titanic-like data.
    """
    out = df.copy()
    out[new_col] = out[sibsp_col].fillna(0) + out[parch_col].fillna(0) + 1
    return out



def log_column(df: pd.DataFrame, column: str, new_col: str = None) -> pd.DataFrame:
    """
    Add log(1 + x) of a non-negative, right-skewed column. Keeps extreme but genuine values
    (e.g. first-class fares) while reducing their leverage in linear models.
    """
    out = df.copy()
    out[new_col or f"log_{column}"] = np.log1p(out[column])
    return out
