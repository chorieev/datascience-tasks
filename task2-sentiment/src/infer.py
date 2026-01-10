import argparse
import joblib

from .config import MODEL_PATH
from .preprocessing import clean_uzbek

def predict_sentiment(text: str) -> str:
    model = joblib.load(MODEL_PATH)
    text_clean = clean_uzbek(text)
    return model.predict([text_clean])[0]

def main():
    parser = argparse.ArgumentParser(description="Uzbek sentiment inference")
    parser.add_argument("--text", type=str, required=True, help="Uzbek text to classify")
    args = parser.parse_args()

    label = predict_sentiment(args.text)
    print(label)

if __name__ == "__main__":
    main()
