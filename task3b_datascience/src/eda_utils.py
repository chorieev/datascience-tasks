"""
EDA helper utilities for Task 3B (Option B: EDA Storyteller).
"""

from __future__ import annotations
import pandas as pd
import numpy as np


def dataset_overview(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a compact overview: shape, dtypes, missingness, duplicates.
    """
    overview = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
        "n_unique": df.nunique(dropna=True)
    }).sort_values("missing_pct", ascending=False)

    overview.attrs["shape"] = df.shape
    overview.attrs["duplicates"] = int(df.duplicated().sum())
    return overview


def numeric_profile(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summary statistics for numeric columns.
    """
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] == 0:
        return pd.DataFrame()
    return num.describe().T


def categorical_profile(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic profile for categorical columns.
    """
    cat = df.select_dtypes(exclude=[np.number])
    rows = []
    for c in cat.columns:
        vc = cat[c].value_counts(dropna=True)
        rows.append({
            "column": c,
            "unique": int(cat[c].nunique(dropna=True)),
            "top": vc.index[0] if len(vc) else None,
            "top_freq": int(vc.iloc[0]) if len(vc) else 0
        })
    return pd.DataFrame(rows).sort_values("unique", ascending=False)
