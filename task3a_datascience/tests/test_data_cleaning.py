import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_cleaning import (missing_summary, drop_sparse_columns, fill_by_group_median,
                           fill_missing_values, detect_outliers_iqr, treat_outliers)
from feature_engineering import add_age_group, add_family_size, log_column


@pytest.fixture
def df():
    return pd.DataFrame({
        "sex": ["m", "m", "f", "f", "m", "f"],
        "pclass": [1, 1, 3, 3, 1, 3],
        "age": [40.0, np.nan, 20.0, 22.0, 50.0, np.nan],
        "deck": [np.nan, np.nan, np.nan, np.nan, "C", np.nan],
        "port": ["S", None, "S", "C", "S", "S"],
        "fare": [10.0, 11.0, 12.0, 13.0, 12.5, 500.0],
    })


def test_missing_summary(df):
    s = missing_summary(df)
    assert s.loc["deck", "missing_count"] == 5
    assert s.index[0] == "deck"


def test_drop_sparse_columns(df):
    out, dropped = drop_sparse_columns(df, max_missing_pct=50)
    assert dropped == ["deck"] and "deck" not in out.columns


def test_fill_by_group_median_uses_group(df):
    out = fill_by_group_median(df, "age", ["sex", "pclass"])
    assert out.loc[1, "age"] == 45.0      # median of male 1st class (40, 50)
    assert out.loc[5, "age"] == 21.0      # median of female 3rd class (20, 22)
    assert df["age"].isna().sum() == 2    # input not modified


def test_fill_missing_values_mode(df):
    out = fill_missing_values(df, strategy_map={"port": "mode"})
    assert out.loc[1, "port"] == "S"


def test_iqr_outliers_and_clip(df):
    rows, bounds = detect_outliers_iqr(df, "fare")
    assert rows.index.tolist() == [5]
    assert treat_outliers(df, "fare", method="clip")["fare"].max() == pytest.approx(bounds.upper)
    with pytest.raises(TypeError):
        detect_outliers_iqr(df, "sex")


def test_features(df):
    out = add_family_size(pd.DataFrame({"sibsp": [1, np.nan], "parch": [2, 0]}))
    assert out["family_size"].tolist() == [4, 1]
    assert add_age_group(pd.DataFrame({"age": [5, 30]}))["age_group"].astype(str).tolist() == ["Child", "Adult"]
    assert log_column(df, "fare")["log_fare"].iloc[0] == pytest.approx(np.log1p(10.0))
