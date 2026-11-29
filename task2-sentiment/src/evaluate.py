from typing import Dict, Any

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

from .config import LABELS


def compute_metrics(y_true, y_pred) -> Dict[str, Any]:
    """
    Metrics used in this project:
    - macro_f1: main metric (classes are imbalanced, ~77% positive)
    - accuracy: reported for reference only
    - per-class precision / recall / F1 (incl. the positive class required by the task)
    - confusion matrix in LABELS order
    """
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    per_class = {
        label: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "support": int(support[i])}
        for i, label in enumerate(LABELS)
    }
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_positive": per_class["positive"]["precision"],
        "recall_positive": per_class["positive"]["recall"],
        "f1_positive": per_class["positive"]["f1"],
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def evaluate_model(name: str, y_true, y_pred, verbose: bool = True) -> Dict[str, Any]:
    """Compute metrics and optionally print a readable report."""
    m = compute_metrics(y_true, y_pred)
    if verbose:
        print("\n" + "=" * 70)
        print(name)
        print("=" * 70)
        print(f"Macro-F1 (main metric): {m['macro_f1']:.4f}")
        print(f"Accuracy:               {m['accuracy']:.4f}")
        print(f"Precision (positive):   {m['precision_positive']:.4f}")
        print(f"Recall (positive):      {m['recall_positive']:.4f}")
        print(f"F1-score (positive):    {m['f1_positive']:.4f}")
        print("\nClassification report (all classes):")
        print(classification_report(y_true, y_pred, labels=LABELS, digits=3, zero_division=0))
        print("Confusion matrix (rows=true, cols=pred; negative, neutral, positive):")
        for row in m["confusion_matrix"]:
            print("  ", row)
    return m
