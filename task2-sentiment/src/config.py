from pathlib import Path

# Project structure
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "uzbek_sentiment_train.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

# Reproducibility
RANDOM_STATE = 42

# Train / validation / test split (fractions of the de-duplicated dataset).
# Validation is used for model selection; test is touched exactly once at the end.
VAL_SIZE = 0.10
TEST_SIZE = 0.10

# Optional sampling for quick experiments only (final results use the full data)
USE_SAMPLE = False
SAMPLE_N = 60000

# Class order for confusion matrix
LABELS = ["negative", "neutral", "positive"]

# Model-selection metric. Classes are imbalanced (~77% positive), so accuracy is
# misleading: always predicting "positive" already scores ~0.77 accuracy.
# Macro-F1 weights every class equally, so the weak neutral class counts.
SELECTION_METRIC = "macro_f1"

# Regularisation strengths tried for each model on the validation set
ALPHA_GRID = [1e-5, 3e-5, 1e-4]

# Dataset label mapping: 5-level rating -> 3 sentiment classes.
# Note: "good" -> positive and "fair" -> neutral is a judgement call; it is one
# reason the neutral class is hard to learn (see the notebook's error analysis).
RATING_TO_SENTIMENT = {
    "excellent": "positive",
    "good": "positive",
    "fair": "neutral",
    "poor": "negative",
    "very poor": "negative",
}
