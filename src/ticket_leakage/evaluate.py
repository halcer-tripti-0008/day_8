"""Metrics chosen for an imbalanced multi-class target."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from .config import CATEGORY_LABELS
from .utils import to_jsonable


def _rounded(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def majority_baseline_accuracy(y_true: Sequence[Any]) -> float:
    values = np.asarray(list(y_true))
    if len(values) == 0:
        return 0.0
    _, counts = np.unique(values, return_counts=True)
    return _rounded(float(counts.max()) / len(values))


def classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted F1 and per-class detail."""
    true = np.asarray(list(y_true))
    pred = np.asarray(list(y_pred))
    if len(true) != len(pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(true) == 0:
        raise ValueError("Cannot score an empty prediction")

    label_list = list(labels or CATEGORY_LABELS)
    macro_f1 = f1_score(
        true, pred, labels=label_list, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        true, pred, labels=label_list, average="weighted", zero_division=0
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, labels=label_list, average=None, zero_division=0
    )
    matrix = confusion_matrix(true, pred, labels=label_list)

    per_class = {
        label: {
            "precision": _rounded(precision[index]),
            "recall": _rounded(recall[index]),
            "f1": _rounded(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(label_list)
    }

    observed = set(true.tolist()) | set(pred.tolist())
    if len(observed) >= 2:
        balanced = balanced_accuracy_score(true, pred)
    else:
        balanced = 1.0 if len(set(true.tolist())) == 1 and true[0] == pred[0] else 0.0

    return to_jsonable(
        {
            "n_samples": int(len(true)),
            "accuracy": _rounded(accuracy_score(true, pred)),
            "macro_f1": _rounded(macro_f1),
            "weighted_f1": _rounded(weighted_f1),
            "balanced_accuracy": _rounded(balanced),
            "majority_baseline_accuracy": majority_baseline_accuracy(true),
            "per_class": per_class,
            "confusion_matrix": matrix.astype(int).tolist(),
            "labels": label_list,
        }
    )


def evaluate_pipeline(
    pipeline: Any,
    features: Any,
    y_true: Sequence[Any],
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Predict and score in one step."""
    predictions = pipeline.predict(features)
    return classification_metrics(y_true, predictions, labels=labels)


def recommend_primary_metric(class_proportions: Mapping[str, float]) -> str:
    """Recommend a metric from the observed class distribution."""
    shares = np.asarray(list(class_proportions.values()), dtype=float)
    if shares.size == 0:
        raise ValueError("class_proportions must not be empty")
    n_classes = int(shares.size)
    largest = float(shares.max())
    if n_classes >= 3 and largest >= 0.35:
        return "macro_f1"
    if largest >= 0.60:
        return "macro_f1"
    return "accuracy"


def accuracy_is_misleading(class_proportions: Mapping[str, float]) -> bool:
    """True when the majority class alone can produce a flattering accuracy."""
    shares = np.asarray(list(class_proportions.values()), dtype=float)
    if shares.size == 0:
        return False
    n_classes = int(shares.size)
    largest = float(shares.max())
    return (n_classes >= 3 and largest >= 0.35) or largest >= 0.60
