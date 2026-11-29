from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import RATING_TO_SENTIMENT
from .preprocessing import clean_uzbek


def load_dataset(csv_path) -> pd.DataFrame:
    """
    Load the raw CSV, map ratings to 3 sentiment classes and add a cleaned `text` column.
    Expects columns: normalized_review_text, rating
    """
    df = pd.read_csv(csv_path)
    df["sentiment"] = df["rating"].map(RATING_TO_SENTIMENT)
    df = df.dropna(subset=["sentiment", "normalized_review_text"]).copy()
    df["text"] = df["normalized_review_text"].astype(str).map(clean_uzbek)
    df = df[df["text"].str.len() > 0]
    return df.reset_index(drop=True)


def deduplicate(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Remove duplicate texts so the same review cannot appear in both train and test.

    - Exact duplicates (same cleaned text, same label) are collapsed to one row.
    - Texts that appear with *different* labels are dropped entirely: they are
      label noise and no model can be right on all of them.

    Returns the de-duplicated frame and a small report of what was removed.
    """
    n_raw = len(df)
    labels_per_text = df.groupby("text")["sentiment"].nunique()
    conflicting = labels_per_text[labels_per_text > 1].index
    df_ok = df[~df["text"].isin(conflicting)]
    df_dedup = df_ok.drop_duplicates(subset=["text"]).reset_index(drop=True)
    report = {
        "rows_raw": n_raw,
        "conflicting_texts_dropped": int(len(conflicting)),
        "rows_after_dedup": len(df_dedup),
    }
    return df_dedup, report


def stratified_sample(df: pd.DataFrame, label_col: str, n: int, random_state: int = 42) -> pd.DataFrame:
    """
    Stratified sample of n rows that preserves class ratios.
    Only for quick experiments; final results use the full data.
    """
    if len(df) <= n:
        return df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    sampled, _ = train_test_split(df, train_size=n, stratify=df[label_col], random_state=random_state)
    return sampled.reset_index(drop=True)


def train_val_test_split(df: pd.DataFrame, label_col: str, val_size: float, test_size: float,
                         random_state: int = 42):
    """Stratified train / validation / test split. Returns three DataFrames."""
    train_val, test = train_test_split(df, test_size=test_size, stratify=df[label_col],
                                       random_state=random_state)
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val[label_col],
                                  random_state=random_state)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
