
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

CLASS_NAMES = [
    "Glioma",
    "Meningioma",
    "Pituitary",
    "No Tumor"
]


def evaluate_model(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim > 1:
        y_true = np.argmax(y_true, axis=1)

    if y_pred.ndim > 1:
        y_pred = np.argmax(y_pred, axis=1)

    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted labels must have equal lengths.")

    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    labels = list(range(len(CLASS_NAMES)))

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, labels=labels,
            average="weighted", zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, labels=labels,
            average="weighted", zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, labels=labels,
            average="weighted", zero_division=0
        ),
        "classification_report": classification_report(
            y_true, y_pred,
            labels=labels,
            target_names=CLASS_NAMES,
            zero_division=0
        )
    }


if __name__ == "__main__":
    print("Brain Tumor Detection - Evaluation Metrics Module")
    print("Classes:", CLASS_NAMES)
