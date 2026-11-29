import argparse
from functools import lru_cache
from typing import List

import joblib

from .config import MODEL_PATH
from .preprocessing import clean_uzbek


@lru_cache(maxsize=1)
def load_model():
    """Load the trained pipeline once and reuse it."""
    return joblib.load(MODEL_PATH)


def predict_sentiment(texts: List[str]) -> List[str]:
    model = load_model()
    return list(model.predict([clean_uzbek(t) for t in texts]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Uzbek sentiment inference")
    parser.add_argument("--text", type=str, nargs="+", required=True,
                        help="One or more Uzbek texts to classify")
    args = parser.parse_args()

    for text, label in zip(args.text, predict_sentiment(args.text)):
        print(f"{label}\t{text}")


if __name__ == "__main__":
    main()
