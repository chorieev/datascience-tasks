from pathlib import Path

# Project structure
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "uzbek_sentiment_train.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"

# Reproducibility
RANDOM_STATE = 42

# Train/test split
TEST_SIZE = 0.2

# Optional sampling (turn off for final full training)
USE_SAMPLE = True
SAMPLE_N = 60000

# Class order for confusion matrix
LABELS = ["negative", "neutral", "positive"]

# Dataset label mapping: 5-star style -> 3 sentiment classes
RATING_TO_SENTIMENT = {
    "excellent": "positive",
    "good": "positive",
    "fair": "neutral",
    "poor": "negative",
    "very poor": "negative",
}
