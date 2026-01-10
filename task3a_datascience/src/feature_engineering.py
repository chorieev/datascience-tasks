"""
Feature Engineering utilities for Task 3A (Option A: Data Cleaning Champion).

Creates business-relevant features:
- age_group: binned age
- income_level: quantile-based income tier
- family_size: example derived feature for Titanic dataset
- customer_value: simple composite score (income * spending_score)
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


def add_income_level(
    df: pd.DataFrame,
    income_col: str = "annual_income",
    new_col: str = "income_level",
    q: int = 3
) -> pd.DataFrame:
    """
    Create an income tier using quantiles. Works best when income is continuous.
    """
    out = df.copy()
    out[new_col] = pd.qcut(out[income_col], q=q, labels=[f"Tier{i+1}" for i in range(q)])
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


def add_customer_value(
    df: pd.DataFrame,
    income_col: str = "annual_income",
    spending_col: str = "spending_score",
    new_col: str = "customer_value"
) -> pd.DataFrame:
    """
    Create a simple composite score; scale factor to keep values readable.
    """
    out = df.copy()
    out[new_col] = (out[income_col] * out[spending_col]) / 100000.0
    return out
