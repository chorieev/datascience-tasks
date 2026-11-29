"""
Train and evaluate Uzbek sentiment classifiers.

Protocol (no test-set leakage):
1. Clean text, map ratings to 3 classes, remove duplicate / conflicting texts.
2. Stratified split: train / validation / test.
3. For each candidate model and each regularisation strength, fit on train and
   score on validation with macro-F1. A majority-class baseline is reported too.
4. Refit the winning configuration on train + validation.
5. Evaluate exactly once on the held-out test set and save model + metrics.
"""
import json
from typing import Dict, Tuple

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline

from .config import (
    DATA_PATH, MODEL_DIR, MODEL_PATH, METRICS_PATH,
    RANDOM_STATE, VAL_SIZE, TEST_SIZE,
    USE_SAMPLE, SAMPLE_N, SELECTION_METRIC, ALPHA_GRID,
)
from .evaluate import evaluate_model, compute_metrics
from .utils import load_dataset, deduplicate, stratified_sample, train_val_test_split


def build_models() -> Dict[str, Pipeline]:
    """Two candidate pipelines with different text representations."""
    return {
        # Model A: word TF-IDF (1-2 grams) + linear SVM (hinge loss)
        "A: word TF-IDF + SGD hinge": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=40000, min_df=3, sublinear_tf=True)),
            ("clf", SGDClassifier(loss="hinge", class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        # Model B: char TF-IDF (3-5 grams) + logistic regression (log loss);
        # robust to spelling and apostrophe variants common in Uzbek reviews
        "B: char TF-IDF + SGD log_loss": Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=40000, min_df=3,
                                      sublinear_tf=True)),
            ("clf", SGDClassifier(loss="log_loss", class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
    }


def prepare_splits(verbose: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    df = load_dataset(DATA_PATH)
    df, report = deduplicate(df)
    if USE_SAMPLE:
        df = stratified_sample(df, "sentiment", SAMPLE_N, random_state=RANDOM_STATE)
    train, val, test = train_val_test_split(df, "sentiment", VAL_SIZE, TEST_SIZE, random_state=RANDOM_STATE)
    report.update({"train": len(train), "val": len(val), "test": len(test)})
    if verbose:
        print("Data:", report)
        print("Class share (train):", train["sentiment"].value_counts(normalize=True).round(3).to_dict())
    return train, val, test, report


def select_model(train: pd.DataFrame, val: pd.DataFrame, verbose: bool = True):
    """Grid over models x alpha, scored on the validation set. Returns (results_df, best_name, best_pipeline)."""
    rows = []
    baseline = DummyClassifier(strategy="most_frequent").fit(train["text"], train["sentiment"])
    m = compute_metrics(val["sentiment"], baseline.predict(val["text"]))
    rows.append({"model": "Baseline: always majority class", "alpha": "-",
                 "val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"]})

    best = (None, None, -1.0)
    for name, pipe in build_models().items():
        for alpha in ALPHA_GRID:
            candidate = clone(pipe).set_params(clf__alpha=alpha)
            candidate.fit(train["text"], train["sentiment"])
            m = compute_metrics(val["sentiment"], candidate.predict(val["text"]))
            rows.append({"model": name, "alpha": f"{alpha:g}",
                         "val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"]})
            if m[SELECTION_METRIC] > best[2]:
                best = (name, candidate, m[SELECTION_METRIC])

    results = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    if verbose:
        print("\nValidation results (model selection uses macro-F1):")
        print(results.to_string(index=False, formatters={
            "val_macro_f1": "{:.4f}".format, "val_accuracy": "{:.4f}".format}))
        print(f"\nSelected: {best[0]} (alpha={best[1].get_params()['clf__alpha']})")
    return results, best[0], best[1]


def main() -> None:
    train, val, test, data_report = prepare_splits()
    results, best_name, best_pipe = select_model(train, val)

    # Refit the selected configuration on train + validation, then test once.
    train_val = pd.concat([train, val], ignore_index=True)
    final_model = clone(best_pipe).fit(train_val["text"], train_val["sentiment"])
    test_metrics = evaluate_model(f"TEST — {best_name}", test["sentiment"], final_model.predict(test["text"]))

    baseline = DummyClassifier(strategy="most_frequent").fit(train_val["text"], train_val["sentiment"])
    baseline_metrics = compute_metrics(test["sentiment"], baseline.predict(test["text"]))
    print(f"\nBaseline on test: macro-F1 {baseline_metrics['macro_f1']:.4f}, "
          f"accuracy {baseline_metrics['accuracy']:.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "selected_model": best_name,
            "alpha": final_model.get_params()["clf__alpha"],
            "sklearn_version": sklearn.__version__,
            "data": data_report,
            "validation": results.to_dict(orient="records"),
            "test": test_metrics,
            "test_baseline": baseline_metrics,
        }, f, indent=2)

    print("\n" + "=" * 70)
    print(f"Saved model:   {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
