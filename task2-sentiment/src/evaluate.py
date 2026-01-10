from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

from .config import LABELS

def evaluate_model(name: str, y_true, y_pred):
    """
    Prints required metrics:
    - Accuracy
    - Precision/Recall/F1 for POSITIVE
    - Confusion Matrix
    Also prints full classification report for completeness.
    """
    acc = accuracy_score(y_true, y_pred)

    # Required: positive class metrics
    p_pos, r_pos, f1_pos, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=["positive"], average=None, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision (positive): {p_pos[0]:.4f}")
    print(f"Recall (positive):    {r_pos[0]:.4f}")
    print(f"F1-score (positive):  {f1_pos[0]:.4f}")

    print("\nClassification report (all classes):")
    print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0))

    print("Confusion matrix (rows=true, cols=pred; negative, neutral, positive):")
    print(cm)

    return {
        "accuracy": float(acc),
        "precision_positive": float(p_pos[0]),
        "recall_positive": float(r_pos[0]),
        "f1_positive": float(f1_pos[0]),
        "confusion_matrix": cm
    }
