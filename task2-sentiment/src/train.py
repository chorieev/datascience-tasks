import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from .config import (
    DATA_PATH, MODEL_DIR, MODEL_PATH,
    RANDOM_STATE, TEST_SIZE,
    USE_SAMPLE, SAMPLE_N
)
from .preprocessing import clean_uzbek
from .utils import load_dataset, stratified_sample
from .evaluate import evaluate_model

def build_models():
    # Model A: word TF-IDF + hinge (SVM-like)
    model_a = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=40000, min_df=3)),
        ("clf", SGDClassifier(loss="hinge", class_weight="balanced", random_state=RANDOM_STATE)),
    ])

    # Model B: char TF-IDF + logistic
    model_b = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=40000, min_df=3)),
        ("clf", SGDClassifier(loss="log_loss", class_weight="balanced", random_state=RANDOM_STATE)),
    ])

    return model_a, model_b

def main():
    # Load + clean
    df = load_dataset(DATA_PATH)
    df["text"] = df["normalized_review_text"].astype(str).map(clean_uzbek)

    # Optional stratified sampling
    if USE_SAMPLE:
        df = stratified_sample(df, "sentiment", SAMPLE_N, random_state=RANDOM_STATE)

    X = df["text"]
    y = df["sentiment"]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    model_a, model_b = build_models()

    # Train + evaluate A
    model_a.fit(X_train, y_train)
    pred_a = model_a.predict(X_test)
    res_a = evaluate_model("Model A: word TF-IDF + SGD hinge", y_test, pred_a)

    # Train + evaluate B
    model_b.fit(X_train, y_train)
    pred_b = model_b.predict(X_test)
    res_b = evaluate_model("Model B: char TF-IDF + SGD log_loss", y_test, pred_b)

    # Choose best model (by accuracy; you may choose F1_positive if preferred)
    best_model = model_b if res_b["accuracy"] >= res_a["accuracy"] else model_a
    best_name = "Model B" if best_model is model_b else "Model A"

    # Save
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    print("\n" + "=" * 70)
    print(f"Saved best model: {best_name}")
    print(f"Path: {MODEL_PATH}")
    print("=" * 70)

if __name__ == "__main__":
    main()
