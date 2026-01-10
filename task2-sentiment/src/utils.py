import pandas as pd
from .config import RATING_TO_SENTIMENT

def load_dataset(csv_path):
    """
    Load CSV and create 3-class sentiment labels from rating.
    Expects columns: normalized_review_text, rating
    """
    df = pd.read_csv(csv_path)

    # Map ratings to sentiment classes
    df["sentiment"] = df["rating"].map(RATING_TO_SENTIMENT)

    # Drop rows that do not map (safety)
    df = df.dropna(subset=["sentiment", "normalized_review_text"]).copy()
    return df

def stratified_sample(df, label_col: str, n: int, random_state: int = 42):
    """
    Stratified sampling to preserve class ratios.
    Useful for fast experiments; disable sampling for final submission results.
    """
    if len(df) <= n:
        return df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    sampled = (
        df.groupby(label_col, group_keys=False)
          .apply(lambda x: x.sample(int(n * len(x) / len(df)), random_state=random_state))
          .sample(frac=1, random_state=random_state)
          .reset_index(drop=True)
    )
    return sampled
